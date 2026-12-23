"""Stage C: PPO on a residual over the frozen source policy + retargeting layer (Revo2).

Training distribution = the 'train' config (held-out capsule and held-out pose excluded).
Logs the adaptation cost (M5): env steps, episodes, wall-clock, and the learning curve
(success vs samples). No real-world or teleoperation data is used.

Usage:
  OMP_NUM_THREADS=1 python scripts/train_residual.py --mode chain --steps 10000000 --seed 0 \
      --out checkpoints/revo2_residual_v1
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


def make_env(source, rkw, rank, seed, res_cost=None, variant=None):
    def _f():
        os.environ["OMP_NUM_THREADS"] = "1"
        sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
        from eval_expert import load_config
        from policies.residual import ResidualRevo2Env
        from policies.residual import RES_COST
        env = ResidualRevo2Env(source, rkw, config=load_config("train"), res_cost=RES_COST if res_cost is None else res_cost, **(variant or {}))
        env.reset(seed=seed * 10_000 + rank)
        return env
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="checkpoints/dex3_source_v3.pt")
    ap.add_argument("--mode", default="chain")
    ap.add_argument("--rp", default="follow")
    ap.add_argument("--contact-aware", action="store_true", help="contact-aware inverse hand map (policies/retarget.py)")
    ap.add_argument("--grasp-frame", action="store_true", help="grasp-frame retargeting (policies/retarget.py)")
    ap.add_argument("--res-cost", type=float, default=None, help="penalty on the residual size (default policies/residual.py RES_COST)")
    ap.add_argument("--no-source", action="store_true", help="from-scratch PPO baseline: no source policy, full action authority")
    ap.add_argument("--local", action="store_true", help="residual sees only palm-frame (world-independent) inputs")
    ap.add_argument("--force-cost", type=float, default=0.0, help="penalty per 10 N of contact force above 12 N")
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--n-envs", type=int, default=48)
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-std", type=float, default=-1.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="checkpoints/revo2_residual_v1")
    a = ap.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
    torch.set_num_threads(4)

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rkw = {"mode": a.mode, "rp": a.rp, "contact_aware": a.contact_aware}
    if a.grasp_frame:
        rkw["grasp_frame"] = True
    src = str(ROOT / a.source)
    venv = SubprocVecEnv([make_env(src, rkw, i, a.seed, a.res_cost, dict(no_source=a.no_source, local=a.local, force_cost=a.force_cost)) for i in range(a.n_envs)], start_method="spawn")
    venv = VecMonitor(venv)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    model = PPO("MlpPolicy", venv, n_steps=a.n_steps, batch_size=4096, n_epochs=5, learning_rate=a.lr,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                target_kl=0.03, seed=a.seed, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=a.log_std,
                                   activation_fn=torch.nn.SiLU))
    # zero-initialise the residual head: training starts exactly at Stage B
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()

    curve, t0 = [], time.time()
    state = dict(eps=0, succ=[], drops=[], ret=[])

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
            n = self.num_timesteps
            k = 200
            row = dict(steps=int(n), episodes=state["eps"], wall_s=round(time.time() - t0, 1),
                       success=float(np.mean(state["succ"][-k:])) if state["succ"] else None,
                       drop=float(np.mean(state["drops"][-k:])) if state["drops"] else None,
                       ret=float(np.mean(state["ret"][-k:])) if state["ret"] else None,
                       std=float(torch.exp(self.model.policy.log_std).mean()))
            curve.append(row)
            print(json.dumps(row), flush=True)
            (out / "curve.json").write_text(json.dumps(curve))
            if len(curve) % 20 == 0:
                self.model.save(out / "ppo_last")
                venv.save(str(out / "vecnorm_last.pkl"))

    model.learn(total_timesteps=a.steps, callback=Log())
    model.save(out / "ppo")
    venv.save(str(out / "vecnorm.pkl"))
    meta = dict(source=None if a.no_source else a.source, retarget=rkw, res_cost=a.res_cost, no_source=a.no_source,
                local=a.local, force_cost=a.force_cost, steps=a.steps, n_envs=a.n_envs, seed=a.seed,
                episodes=state["eps"], wall_s=time.time() - t0, real_or_teleop_samples=0,
                train_config="train (held-out object and pose excluded)",
                residual=dict(hand_scale=__import__("policies.residual", fromlist=["x"]).HAND_SCALE,
                              palm_scale=__import__("policies.residual", fromlist=["x"]).PALM_SCALE,
                              res_cost=__import__("policies.residual", fromlist=["x"]).RES_COST,
                              res_rate=__import__("policies.residual", fromlist=["x"]).RES_RATE,
                              drop_penalty=__import__("policies.residual", fromlist=["x"]).DROP_PENALTY))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    venv.close()


if __name__ == "__main__":
    main()
