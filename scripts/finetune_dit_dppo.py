"""Stage C for the DiT source with RL: a compact DPPO (Ren et al. 2024, arXiv:2409.00588) on Revo2.

The flow sampler is made stochastic: each of the K Euler steps adds N(0, sigma^2) noise, so every denoising
step is a Gaussian with a likelihood, and PPO can treat the K steps as actions (one clipped ratio per step).
  policy step  one 16-action chunk sampled from the current Dex3-frame observation; the first 8 actions run
               through T_act; the environment reward over those 8 control steps is summed (Stage C reward:
               progress potential, +10 success, -5 drop, no action-rate term)
  trained      the last `--train-blocks` DiT blocks, the final
               adaLN and the output layer; a separate value MLP on the observation
  budget       `--steps` control steps (10 M, as Stage C); validation (V1, V2) every `--val-every` updates,
               and the best validation checkpoint is exported. Test configurations are never used.
The DiT runs batched on the GPU in this process; the environments run in subprocesses.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 \
      python scripts/finetune_dit_dppo.py --source checkpoints/dex3_source_dit.pt --out checkpoints/revo2_dit_dppo
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import gymnasium as gym
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
RKW = dict(mode="chain", contact_aware=True, grasp_frame=True)
H, A, EXEC = 16, 26, 8


class ChunkEnv(gym.Env):
    """Revo2 through the fixed translators; one step = one Dex3 action chunk, of which EXEC actions run."""

    def __init__(self, cfg_name="train", seed=0, rkw=None):
        os.environ["OMP_NUM_THREADS"] = "1"
        import torch
        torch.set_num_threads(1)
        import yaml
        from envs.handover import HandoverEnv
        from eval_expert import load_config
        from policies.retarget import Retargeter
        self.env = HandoverEnv("revo2")
        self.rt = Retargeter(self.env, **(rkw or RKW))
        cfgs = {"train": load_config("train")}
        cfgs.update(yaml.safe_load((ROOT / "configs" / "validation.yaml").read_text())["configs"])
        self.cfg = cfgs[cfg_name]
        self.action_space = gym.spaces.Box(-1, 1, (H * A,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (137,), np.float32)
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=int(self._rng.integers(2**31)), options={"config": self.cfg})
        self.rt.reset()
        return self.rt.obs_to_source(obs).astype(np.float32), info

    def step(self, chunk):
        chunk = np.clip(np.asarray(chunk, np.float32).reshape(H, A), -1, 1)
        R, term, trunc, info = 0.0, False, False, {}
        for a_src in chunk[:EXEC]:
            a = self.rt.action_to_target(a_src)
            prev = self.env.prev_action
            obs, r, term, trunc, info = self.env.step(a)
            if prev is not None:
                r += 0.01 * float(np.sum((a.astype(np.float32) - prev) ** 2))
            if info["events"]["drop"]:
                r -= 3.0                                    # drop total -5, as in Stage C
            R += r
            o = self.rt.obs_to_source(obs)
            if term or trunc:
                break
        return o.astype(np.float32), float(R), term, trunc, info


def make_env(cfg_name, seed, rkw=None):
    def _f():
        sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
        return ChunkEnv(cfg_name, seed, rkw)
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="checkpoints/dex3_source_dit.pt")
    ap.add_argument("--out", default="checkpoints/revo2_dit_dppo")
    ap.add_argument("--steps", type=int, default=10_000_000, help="control steps")
    ap.add_argument("--n-envs", type=int, default=24)
    ap.add_argument("--horizon", type=int, default=48, help="chunks per env per update")
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--noisy-steps", type=int, default=3, help="only the last denoising steps are stochastic (as in DPPO)")
    ap.add_argument("--train-blocks", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--mb", type=int, default=256)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--val-eps", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0, help="training seed (network noise and training episodes; validation seeds are fixed)")
    ap.add_argument("--val-procs", type=int, default=8, help="validation workers (process-limit friendly)")
    ap.add_argument("--translator", default=None, help="JSON file of translator kwargs (default: the MLP translator)")
    a = ap.parse_args()
    import torch
    import torch.nn as nn
    from stable_baselines3.common.vec_env import SubprocVecEnv
    import json
    rkw = json.loads((ROOT / a.translator).read_text()) if a.translator else dict(RKW)
    from policies.chunk_dit import FlowDiT
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 8)))
    else:   # share the GPU safely: hard cap on this process's memory (GB), so other jobs keep their headroom
        cap = float(os.environ.get("GPU_MEM_CAP_GB", 1.2))
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
    torch.manual_seed(a.seed)
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    ck = torch.load(ROOT / a.source, map_location="cpu", weights_only=False)
    m = FlowDiT(**ck["model_cfg"]).to(dev); m.load_state_dict(ck["state_dict"])
    assert m.K == 1, "DPPO here uses the current-observation DiT"
    for p in m.parameters():
        p.requires_grad_(False)
    params = [p for mod in [*m.blocks[-a.train_blocks:], m.ada_f, m.out] for p in mod.parameters()]
    for p in params:
        p.requires_grad_(True)
    names = [f"blocks.{len(m.blocks) - a.train_blocks + i}" for i in range(a.train_blocks)] + ["ada_f", "out"]
    vf = nn.Sequential(nn.Linear(137, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1)).to(dev)
    opt_pi = torch.optim.Adam(params, lr=a.lr)
    opt_v = torch.optim.Adam(vf.parameters(), lr=3e-4)
    n_train = sum(p.numel() for p in params)
    log(json.dumps(dict(trainable=names, trainable_params=n_train, sigma=a.sigma, noisy_steps=a.noisy_steps,
                        flow_steps=a.flow_steps, lr=a.lr)))

    def z(o):
        return ((o - m.obs_mean) / m.obs_std).clamp(-10, 10) * m.obs_mask

    @torch.no_grad()
    def act(o):
        """Sample chunks for a batch of observations; returns (chunk, chain, logp)."""
        c = m.cond(o[:, None])
        x = torch.randn(o.shape[0], H, A, device=dev)
        chain = [x]
        for k in range(a.flow_steps):
            t = torch.full((o.shape[0],), k / a.flow_steps, device=dev)
            x = x + m.velocity(x, t, c) / a.flow_steps
            if k >= a.flow_steps - a.noisy_steps:
                x = x + a.sigma * torch.randn_like(x)
            chain.append(x)
        chain = torch.stack(chain, 1)
        return x, chain, m.chain_logprob(c, chain, a.flow_steps, a.sigma, a.noisy_steps)

    def save(path, extra):
        torch.save(dict(model_cfg=m.cfg, state_dict={k: v.detach().cpu() for k, v in m.state_dict().items()},
                        stride=ck["stride"], exec_steps=EXEC,
                        meta=dict(ck.get("meta", {}), hand="dex3", sample_sigma=a.sigma, noisy_steps=a.noisy_steps, translator=rkw, seed=a.seed, **extra)), path)

    def validate():
        # the same val_eps episode seeds as before, run in batches over at most val_procs workers
        vs = []
        for cfg_name in ("V1_inner_pose", "V2_lateral_pose"):
            succ_all = []
            for b0 in range(0, a.val_eps, a.val_procs):
                n = min(a.val_procs, a.val_eps - b0)
                venv = SubprocVecEnv([make_env(cfg_name, 3_000_000 + b0 + i, rkw) for i in range(n)], start_method="spawn")
                o = torch.as_tensor(venv.reset(), device=dev)
                done = np.zeros(n, bool); succ = np.zeros(n, bool)
                while not done.all():
                    x, _, _ = act(o)
                    ob, r, d, infos = venv.step(x.clamp(-1, 1).reshape(n, -1).cpu().numpy())
                    for i in range(n):
                        if d[i] and not done[i]:
                            done[i] = True; succ[i] = bool(infos[i].get("success", False))
                    o = torch.as_tensor(ob, device=dev)
                venv.close(); succ_all.append(succ)
            vs.append(float(np.concatenate(succ_all).mean()))
        return vs

    venv = SubprocVecEnv([make_env("train", 1000 + 100_000 * a.seed + i, rkw) for i in range(a.n_envs)], start_method="spawn")
    o = torch.as_tensor(venv.reset(), device=dev)
    gamma, lam = 0.99 ** EXEC, 0.95
    ret_rms, ret_run = [1.0], np.zeros(a.n_envs)
    t0, steps, it, best, eps_succ, history = time.time(), 0, 0, None, [], []
    v0 = validate(); best = (0, float(np.mean(v0))); save(out / "policy.pt", dict(dppo_update=0, val=v0))
    log(json.dumps(dict(update=0, val=v0)))
    while steps < a.steps:
        O, CH, LP, R, D, V = [], [], [], [], [], []
        for _ in range(a.horizon):
            x, chain, lp = act(o)
            with torch.no_grad():
                v = vf(z(o)).squeeze(-1)
            ob, r, d, infos = venv.step(x.clamp(-1, 1).reshape(a.n_envs, -1).cpu().numpy())
            for i, info in enumerate(infos):
                if d[i]:
                    eps_succ.append(float(info.get("success", False)))
                    if info.get("TimeLimit.truncated", False) and "terminal_observation" in info:
                        with torch.no_grad():   # bootstrap a truncated episode from its last state
                            r[i] += gamma * float(vf(z(torch.as_tensor(info["terminal_observation"], device=dev)[None])))
            ret_run = ret_run * gamma + r
            ret_rms.append(float(np.std(ret_run)) + 1e-3); ret_run[d] = 0
            O.append(o); CH.append(chain); LP.append(lp); V.append(v)
            R.append(torch.as_tensor(r, dtype=torch.float32, device=dev)); D.append(torch.as_tensor(d, dtype=torch.float32, device=dev))
            o = torch.as_tensor(ob, device=dev)
            steps += a.n_envs * EXEC
        scale = float(np.mean(ret_rms[-1000:]))
        with torch.no_grad():
            v_last = vf(z(o)).squeeze(-1)
        R = torch.stack(R) / scale; D = torch.stack(D); V = torch.stack(V)
        adv = torch.zeros_like(R); g = torch.zeros(a.n_envs, device=dev)
        for t in reversed(range(a.horizon)):
            nv = v_last if t == a.horizon - 1 else V[t + 1]
            delta = R[t] + gamma * nv * (1 - D[t]) - V[t]
            g = delta + gamma * lam * (1 - D[t]) * g
            adv[t] = g
        ret = adv + V
        O, CH, LP = torch.cat(O), torch.cat(CH), torch.cat(LP)
        adv, ret = adv.reshape(-1), ret.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n, kl_hit = len(O), False
        for ep in range(a.epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, a.mb):
                b = perm[i:i + a.mb]
                c = m.cond(O[b][:, None])
                lp = m.chain_logprob(c, CH[b], a.flow_steps, a.sigma, a.noisy_steps)
                logr = lp - LP[b]
                ratio = logr.exp()
                adv_b = adv[b][:, None]
                pl = -torch.min(ratio * adv_b, ratio.clamp(1 - a.clip, 1 + a.clip) * adv_b).mean()
                opt_pi.zero_grad(); pl.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt_pi.step()
                vl = ((vf(z(O[b])).squeeze(-1) - ret[b]) ** 2).mean()
                opt_v.zero_grad(); vl.backward(); opt_v.step()
                with torch.no_grad():
                    kl = float(((ratio - 1) - logr).mean())
                if kl > a.target_kl:
                    kl_hit = True; break
            if kl_hit:
                break
        it += 1
        row = dict(update=it, steps=steps, wall_s=round(time.time() - t0, 1),
                   success=float(np.mean(eps_succ[-200:])) if eps_succ else None, episodes=len(eps_succ),
                   kl=round(kl, 4), epochs=ep + 1)
        if it % a.val_every == 0 or steps >= a.steps:
            vs = validate(); row["val"] = vs
            if float(np.mean(vs)) > best[1]:
                best = (it, float(np.mean(vs))); save(out / "policy.pt", dict(dppo_update=it, val=vs))
            save(out / "last.pt", dict(dppo_update=it, val=vs))
        history.append(row); log(json.dumps(row))
        (out / "history.json").write_text(json.dumps(dict(history=history, best_update=best[0], best_val=best[1],
                                                          trainable=names, trainable_params=n_train), indent=1))
    venv.close()
    log(f"best validation at update {best[0]}: {best[1]:.3f}; exported {out / 'policy.pt'}")


if __name__ == "__main__":
    main()
