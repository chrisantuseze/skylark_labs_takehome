"""Distil the Stage C seed ensemble into ONE residual network (DEVIATIONS L25).

The teacher is the deployed ensemble: the frozen Dex3 source + grasp-frame retargeting + the average
of the bounded corrections of several PPO residuals. The student is a single PPO residual with the
same architecture and observation normalisation as the first member (it starts from that member's
weights). It is trained by DAgger-style on-policy distillation:

  round 0     the teacher drives; every step is labelled with the teacher's averaged correction
  round k>0   the student drives (with probability 1 - beta_k per step), the teacher labels every step
  each round  regress the student's mean action onto the labels over all data so far

Only the training distribution (configs/eval_matrix.yaml `train`, training objects) is used, with
episode seeds disjoint from evaluation (0-2 x 1e6 + i) and validation seeds. No held-out object or
pose is seen. The output directory is a drop-in residual checkpoint: ppo.zip, vecnorm.pkl, meta.json.

  python scripts/distill_residual.py --teachers checkpoints/revo2_gf_ppo_s{0,1,2} \
      --out checkpoints/experiments/revo2_gf_ppo_distilled
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import pickle
import shutil
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

RKW = dict(mode="chain", contact_aware=True, grasp_frame=True)
SEED_BASE = 50_000_000
_W = {}


def _episode(args):
    source, teachers, student_dir, seed, beta = args
    import torch
    torch.set_num_threads(1)
    from envs.handover import HandoverEnv
    from eval_expert import load_config
    from policies.residual import ResidualAgent
    from stable_baselines3 import PPO
    if "env" not in _W:
        _W["env"] = HandoverEnv("revo2")
        _W["teacher"] = ResidualAgent("revo2", source, residual=teachers, **RKW)
        with open(pathlib.Path(teachers[0]) / "vecnorm.pkl", "rb") as f:
            vn = pickle.load(f)
        _W["norm"] = (vn.obs_rms.mean.astype(np.float32), vn.obs_rms.var.astype(np.float32), vn.clip_obs, vn.epsilon)
        _W["cfg"] = load_config("train")
    if "student" not in _W or _W["student_dir"] != student_dir:
        _W["student"] = PPO.load(pathlib.Path(student_dir) / "ppo.zip", device="cpu") if student_dir else None
        _W["student_dir"] = student_dir
    env, teacher, student = _W["env"], _W["teacher"], _W["student"]
    mu, var, clip, eps = _W["norm"]
    rng = np.random.default_rng(seed + 1)
    obs, _ = env.reset(seed=seed, options={"config": _W["cfg"]})
    teacher.reset(env)
    X, Y = [], []
    done, info = False, {}
    while not done:
        a_t = teacher.act(obs)                       # updates teacher.last_ro / last_res / last_base
        x = np.clip((teacher.last_ro - mu) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
        X.append(x); Y.append(teacher.last_res.astype(np.float32))
        if student is None or rng.random() < beta:
            a = a_t
        else:
            r = np.clip(student.predict(x, deterministic=True)[0], -1, 1)
            a = np.clip(teacher.last_base + teacher.scale * r, -1, 1)
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    return np.stack(X), np.stack(Y), bool(info["success"])


def collect(pool, source, teachers, student_dir, seeds, beta):
    out = pool.map(_episode, [(source, teachers, student_dir, s, beta) for s in seeds])
    X = np.concatenate([o[0] for o in out]); Y = np.concatenate([o[1] for o in out])
    return X, Y, float(np.mean([o[2] for o in out]))


def train(model, X, Y, w, epochs, lr, bs=2048):
    import torch
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    if pol.share_features_extractor is False:
        params += list(pol.pi_features_extractor.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    Xt, Yt, wt = torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(w)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            mean = pol.get_distribution(Xt[idx]).distribution.mean
            loss = (wt * (mean - Yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="checkpoints/dex3_source_v3.pt")
    ap.add_argument("--teachers", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=480, help="episodes per round")
    ap.add_argument("--betas", default="1.0,0.5,0.0", help="teacher-control probability per round (last repeats)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--procs", type=int, default=40)
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    import torch
    from stable_baselines3 import PPO
    from policies.residual import HAND_SCALE, PALM_SCALE
    torch.manual_seed(0)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    first = ROOT / a.teachers[0]
    shutil.copy(first / "vecnorm.pkl", out / "vecnorm.pkl")
    model = PPO.load(first / "ppo.zip", device="cpu")
    n = (model.action_space.shape[0] - 12) // 2
    # weight each output by its command scale, so the loss is the error in the executed command
    w = np.concatenate([[PALM_SCALE] * 6 + [HAND_SCALE] * n] * 2).astype(np.float32)
    betas = [float(b) for b in a.betas.split(",")]
    teachers = [str(ROOT / t) for t in a.teachers]
    X = np.zeros((0, model.observation_space.shape[0]), np.float32); Y = np.zeros((0, len(w)), np.float32)
    hist, t0, student_dir = [], time.time(), None
    ctx = mp.get_context("spawn")
    os.environ["OMP_NUM_THREADS"] = "1"
    for k in range(a.rounds):
        beta = betas[min(k, len(betas) - 1)]
        seeds = [SEED_BASE + k * 100_000 + i for i in range(a.episodes)]
        with ctx.Pool(a.procs) as pool:
            Xk, Yk, succ = collect(pool, str(ROOT / a.source), teachers, student_dir, seeds, beta)
        X, Y = np.concatenate([X, Xk]), np.concatenate([Y, Yk])
        torch.set_num_threads(a.threads)
        loss = train(model, X, Y, w, a.epochs, a.lr)
        model.save(out / "ppo.zip")
        student_dir = str(out)
        h = dict(round=k, beta=beta, rollout_success=succ, steps_round=len(Xk), steps_total=len(X), loss=loss,
                 wall_s=round(time.time() - t0, 1))
        hist.append(h)
        print(json.dumps(h), flush=True)
    meta = json.loads((first / "meta.json").read_text())
    meta.update(kind="distilled_ensemble", teachers=a.teachers, init=a.teachers[0],
                distill=dict(rounds=a.rounds, episodes_per_round=a.episodes, betas=betas, epochs=a.epochs, lr=a.lr,
                             loss="command-scale-weighted MSE on the mean action", train_config="train",
                             seed_base=SEED_BASE, history=hist),
                real_or_teleop_samples=0)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
