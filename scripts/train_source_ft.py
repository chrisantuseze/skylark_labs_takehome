"""Ablation: PPO fine-tuning of the source MLP's own weights through the fixed translators (policies/source_ft.py).

Same reward, 10 M-step budget, rollout size (9216 steps per update) and training distribution as Stage C.
The critic is warmed up first (actor frozen for the first --critic-warmup steps), so early updates with an
untrained value function do not wreck the pretrained policy. The result is exported in the source's own
format, so the Stage B agent evaluates it unchanged (--agent retarget --ckpt <run>/source_ft.pt).

Usage:
  OMP_NUM_THREADS=1 python scripts/train_source_ft.py --n-envs 16 --out checkpoints/source_ft/all_layers
"""
from __future__ import annotations

import argparse
import json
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


def make_env(rank, seed, rkw=None):
    def _f():
        os.environ["OMP_NUM_THREADS"] = "1"
        sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
        from eval_expert import load_config
        from policies.source_ft import SourceFTEnv
        env = SourceFTEnv(rkw or RKW, config=load_config("train"))
        env.reset(seed=seed * 10_000 + rank)
        return env
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--rollout", type=int, default=9216, help="steps per PPO update (Stage C: 36 envs x 256)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--critic-warmup", type=int, default=300_000)
    ap.add_argument("--train-layers", default="all", help="'all', or the source's linear layers to train, e.g. '6,9' "
                    "(net.6 = third hidden layer, net.9 = output layer; LayerNorms after them included)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--translator", default=None, help="JSON file of translator kwargs (default: the MLP translator)")
    a = ap.parse_args()
    import json
    rkw = json.loads((ROOT / a.translator).read_text()) if a.translator else dict(RKW)
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
    from policies.headswap import exploration_log_std
    from policies.mlp import MLPPolicy
    from policies.source_ft import export_source, make_sb3_policy_class
    torch.set_num_threads(4)
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    venv = SubprocVecEnv([make_env(i, a.seed, rkw) for i in range(a.n_envs)], start_method="spawn")
    venv = VecMonitor(venv)
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)   # the source keeps its own normaliser

    src = MLPPolicy.load(SRC)
    template = MLPPolicy.load(SRC)
    head_sd = {k: v.clone() for k, v in src.net[-1].state_dict().items()}
    n_steps = a.rollout // a.n_envs
    model = PPO(make_sb3_policy_class(src), venv, n_steps=n_steps, batch_size=4096, n_epochs=5, learning_rate=a.lr,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                target_kl=0.03, seed=a.seed, device="cpu", verbose=0,
                policy_kwargs=dict(log_std_init=-1.5, ortho_init=False))
    pol = model.policy
    with torch.no_grad():
        pol.action_net.load_state_dict(head_sd)                 # the source's output layer
        ls = exploration_log_std(n_hand=7)                        # Dex3: 6 palm + 7 finger dims per side
        pol.log_std.copy_(torch.as_tensor(ls))
    trunk = pol.mlp_extractor.trunk
    if a.train_layers == "all":
        mods = [*trunk, pol.action_net]
    else:
        ids = [int(i) for i in a.train_layers.split(",")]
        mods = [pol.action_net] if 9 in ids else []
        for i in ids:
            if i < len(trunk):
                mods += [trunk[i], trunk[i + 1]]           # the linear layer and the LayerNorm after it
    for p in trunk.parameters():
        p.requires_grad_(False)
    pol.action_net.requires_grad_(False)
    actor = [p for mod in mods for p in mod.parameters()] + [pol.log_std]
    n_actor = sum(p.numel() for mod in mods for p in mod.parameters())
    for p in actor:
        p.requires_grad_(False)                                   # critic warm-up first
    print(json.dumps(dict(trainable_actor_params=n_actor, n_steps=n_steps)), flush=True)

    curve, t0, state = [], time.time(), dict(eps=0, succ=[], drops=[], ret=[], unfrozen=False)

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
            if not state["unfrozen"] and self.num_timesteps >= a.critic_warmup:
                for p in actor:
                    p.requires_grad_(True)
                state["unfrozen"] = True
                print(json.dumps(dict(actor_unfrozen_at=int(self.num_timesteps))), flush=True)
            k = 200
            row = dict(steps=int(self.num_timesteps), episodes=state["eps"], wall_s=round(time.time() - t0, 1),
                       success=float(np.mean(state["succ"][-k:])) if state["succ"] else None,
                       drop=float(np.mean(state["drops"][-k:])) if state["drops"] else None,
                       ret=float(np.mean(state["ret"][-k:])) if state["ret"] else None, actor_training=state["unfrozen"])
            curve.append(row); print(json.dumps(row), flush=True)
            (out / "curve.json").write_text(json.dumps(curve))
            if len(curve) % 20 == 0:
                export_source(self.model.policy, template).save(out / "source_ft_last.pt", dict(template.meta, fine_tuned_steps=int(self.num_timesteps)))

    model.learn(total_timesteps=a.steps, callback=Log())
    meta = dict(template.meta, name="dex3_source_v3_ppo_ft", fine_tuned=dict(
        method="PPO on source weights through the fixed grasp-frame translators (Revo2)", train_layers=a.train_layers,
        steps=a.steps, n_envs=a.n_envs, lr=a.lr, critic_warmup=a.critic_warmup, seed=a.seed, translator=rkw,
        trainable_actor_params=n_actor, episodes=state["eps"], wall_s=time.time() - t0, real_or_teleop_samples=0))
    export_source(pol, template).save(out / "source_ft.pt", meta)
    (out / "meta.json").write_text(json.dumps(meta["fine_tuned"], indent=1))
    venv.close()


if __name__ == "__main__":
    main()
