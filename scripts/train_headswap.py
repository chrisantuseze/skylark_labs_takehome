"""Ablation: conventional fine-tuning ("head swap") as an alternative to the Stage C residual.

See policies/headswap.py. Three steps, all on the training distribution only:
  collect  roll out Stage B (frozen source + grasp-frame translators) on Revo2, record (Revo2 obs, Revo2 command)
  bc       fit the new input layer and head to those pairs, pretrained trunk frozen
  ppo      fine-tune with the Stage C reward and budget (io: new layers only; full: every layer)

Usage:
  python scripts/train_headswap.py collect --episodes 400 --out checkpoints/headswap/stageB_rollouts.npz
  python scripts/train_headswap.py bc --data checkpoints/headswap/stageB_rollouts.npz --out checkpoints/headswap/bc.pt
  python scripts/train_headswap.py ppo --init bc --train io --out checkpoints/headswap/ppo_bc_io
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SRC = str(ROOT / "checkpoints/dex3_source_v3.pt")
RKW = dict(mode="chain", contact_aware=True, grasp_frame=True)
_W = {}


def _rollout(args):
    """One episode. Stage B labels every step; with a student, the student acts (prob 1 - beta per step)."""
    seed, student, beta = args
    os.environ["OMP_NUM_THREADS"] = "1"
    from eval_expert import load_config
    from envs.handover import HandoverEnv
    from policies.retarget import RetargetAgent
    if "env" not in _W:
        _W["env"] = HandoverEnv("revo2")
        _W["agent"] = RetargetAgent("revo2", SRC, **RKW)
        _W["cfg"] = load_config("train")
    if student and _W.get("student_path") != student:
        from policies.headswap import HeadSwapAgent
        _W["student"], _W["student_path"] = HeadSwapAgent("revo2", model=student), student
    env, ag = _W["env"], _W["agent"]
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed, options={"config": _W["cfg"]})
    ag.reset(env)
    O, A, done, info = [], [], False, {}
    while not done:
        a = ag.act(obs)                                  # Stage B label (keeps its grasp-frame state current)
        O.append(obs.astype(np.float32)); A.append(np.clip(a, -1, 1).astype(np.float32))
        if student and rng.random() > beta:
            a = _W["student"].act(obs)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
    return np.array(O), np.array(A), bool(info["success"])


def collect(a):
    # seeds disjoint from the test (1e6..) and validation seeds; each DAgger round gets its own block
    seeds = [5_000_000 + 100_000 * a.round + i for i in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.procs) as p:
        res = p.map(_rollout, [(s, a.student, a.beta) for s in seeds])
    O = np.concatenate([r[0] for r in res]); A = np.concatenate([r[1] for r in res])
    ep = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(res)])
    succ = np.array([r[2] for r in res])
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    if a.append and out.exists():
        d = np.load(out)
        O, A = np.concatenate([d["obs"], O]), np.concatenate([d["act"], A])
        ep = np.concatenate([d["ep"], ep + d["ep"].max() + 1]); succ = np.concatenate([d["success"], succ])
    np.savez_compressed(out, obs=O, act=A, ep=ep, success=succ)
    print(json.dumps(dict(round=a.round, episodes=len(res), pairs=len(O), rollout_success=float(np.mean([r[2] for r in res])))))


def bc(a):
    import torch
    from policies.headswap import HeadSwapNet
    torch.manual_seed(0); torch.set_num_threads(16)
    d = np.load(ROOT / a.data)
    O, A, ep = d["obs"], d["act"], d["ep"]
    val = ep % 10 == 0
    net = HeadSwapNet(O.shape[1], A.shape[1], SRC)
    net.obs_mean.copy_(torch.as_tensor(O[~val].mean(0))); net.obs_std.copy_(torch.as_tensor(O[~val].std(0) + 1e-3))
    for p in net.trunk.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam([*net.in_layer.parameters(), *net.head.parameters()], lr=1e-3)
    Ot, At = torch.as_tensor(O[~val]), torch.as_tensor(A[~val])
    Ov, Av = torch.as_tensor(O[val]), torch.as_tensor(A[val])
    log = []
    for e in range(a.epochs):
        perm = torch.randperm(len(Ot))
        for i in range(0, len(Ot), 4096):
            idx = perm[i:i + 4096]
            loss = ((net(Ot[idx]) - At[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            vl = float(((net(Ov).clamp(-1, 1) - Av) ** 2).mean())
        log.append(dict(epoch=e, train=float(loss), val=vl)); print(json.dumps(log[-1]), flush=True)
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out)
    out.with_suffix(".json").write_text(json.dumps(dict(data=a.data, pairs=int(len(O)), log=log), indent=1))


def make_env(rank, seed):
    def _f():
        os.environ["OMP_NUM_THREADS"] = "1"
        sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
        from eval_expert import load_config
        from policies.residual import ResidualRevo2Env
        env = ResidualRevo2Env(SRC, RKW, config=load_config("train"), res_cost=0.0, no_source=True)
        env.reset(seed=seed * 10_000 + rank)
        return env
    return _f


def ppo(a):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
    from policies.headswap import HeadSwapNet, export_actor, exploration_log_std, make_sb3_policy_class
    torch.set_num_threads(4)
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    venv = SubprocVecEnv([make_env(i, a.seed) for i in range(a.n_envs)], start_method="spawn")
    venv = VecMonitor(venv)
    # observation normalisation lives inside the network (fixed, from the BC data), so the BC init stays valid
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)

    net = HeadSwapNet(151, 24, SRC)
    if a.init == "bc":
        net.load_state_dict(torch.load(ROOT / a.bc, map_location="cpu", weights_only=False))
    else:   # random new layers; normalisation statistics still from Stage B rollouts (no labels used)
        d = np.load(ROOT / a.data)
        net.obs_mean.copy_(torch.as_tensor(d["obs"].mean(0))); net.obs_std.copy_(torch.as_tensor(d["obs"].std(0) + 1e-3))
    head_sd = {k: v.clone() for k, v in net.head.state_dict().items()}
    net.head = torch.nn.Identity()                     # SB3's action_net becomes the head
    model = PPO(make_sb3_policy_class(net), venv, n_steps=256, batch_size=4096, n_epochs=5, learning_rate=a.lr,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                target_kl=0.03, seed=a.seed, device="cpu", verbose=0,
                policy_kwargs=dict(log_std_init=-1.5, ortho_init=False))
    pol = model.policy
    with torch.no_grad():
        pol.action_net.load_state_dict(head_sd)        # SB3 builds its own output layer: put the head in it
        pol.log_std.copy_(torch.as_tensor(exploration_log_std()))
    if a.train == "io":
        for p in pol.mlp_extractor.net.trunk.parameters():
            p.requires_grad_(False)
    n_train = sum(p.numel() for n, p in pol.named_parameters()
                  if p.requires_grad and not n.startswith(("mlp_extractor.vf", "value_net")))
    print(json.dumps(dict(trainable_actor_params=n_train)), flush=True)

    curve, t0, state = [], time.time(), dict(eps=0, succ=[], drops=[], ret=[])

    class Log(BaseCallback):
        def _on_step(self):
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done:
                    state["eps"] += 1
                    state["succ"].append(float(info.get("success", False)))
                    state["drops"].append(float(info.get("events", {}).get("drop", False)))
                    if "episode" in info:
                        state["ret"].append(info["episode"]["r"])
            return True

        def _on_rollout_end(self):
            k = 200
            row = dict(steps=int(self.num_timesteps), episodes=state["eps"], wall_s=round(time.time() - t0, 1),
                       success=float(np.mean(state["succ"][-k:])) if state["succ"] else None,
                       drop=float(np.mean(state["drops"][-k:])) if state["drops"] else None,
                       ret=float(np.mean(state["ret"][-k:])) if state["ret"] else None)
            curve.append(row); print(json.dumps(row), flush=True)
            (out / "curve.json").write_text(json.dumps(curve))
            if len(curve) % 20 == 0:
                torch.save(export_actor(self.model.policy), out / "policy_last.pt")

    model.learn(total_timesteps=a.steps, callback=Log())
    model.save(out / "ppo")
    torch.save(export_actor(pol), out / "policy.pt")
    (out / "meta.json").write_text(json.dumps(dict(init=a.init, train=a.train, steps=a.steps, n_envs=a.n_envs,
                                                   seed=a.seed, lr=a.lr, trainable_actor_params=n_train,
                                                   episodes=state["eps"], wall_s=time.time() - t0,
                                                   real_or_teleop_samples=0), indent=1))
    venv.close()


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect"); c.add_argument("--episodes", type=int, default=400); c.add_argument("--procs", type=int, default=24)
    c.add_argument("--out", default="checkpoints/headswap/stageB_rollouts.npz")
    c.add_argument("--student", default=None, help="DAgger: HeadSwapNet .pt that acts; Stage B still labels")
    c.add_argument("--beta", type=float, default=0.0); c.add_argument("--round", type=int, default=0)
    c.add_argument("--append", action="store_true")
    b = sp.add_parser("bc"); b.add_argument("--data", default="checkpoints/headswap/stageB_rollouts.npz")
    b.add_argument("--epochs", type=int, default=40); b.add_argument("--out", default="checkpoints/headswap/bc.pt")
    p = sp.add_parser("ppo"); p.add_argument("--init", choices=["bc", "random"], required=True)
    p.add_argument("--train", choices=["io", "full"], required=True)
    p.add_argument("--bc", default="checkpoints/headswap/bc.pt"); p.add_argument("--data", default="checkpoints/headswap/stageB_rollouts.npz")
    p.add_argument("--steps", type=int, default=10_000_000); p.add_argument("--n-envs", type=int, default=36)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(collect=collect, bc=bc, ppo=ppo)[a.cmd](a)


if __name__ == "__main__":
    main()
