"""Probe: behaviour-clone Stage B into a flow-matching DiT chunk policy (policies/chunk_dit.py).

Data: the clean Stage B rollouts in checkpoints/headswap/stageB_rollouts.npz (the first 600 episodes, where
the executed action is Stage B's own; later DAgger rounds are excluded). The same data initialised the MLP
head swap, so the two are directly comparable.

Usage (GPU):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python scripts/train_dit_clone.py --hist 4 --out checkpoints/dit_clone/hist4
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policies.chunk_dit import FlowDiT  # noqa: E402


def windows(ep, K, stride, H):
    """Index arrays: history (N, K) and future chunk (N, H), clamped inside each episode."""
    n = len(ep)
    starts = np.r_[0, np.flatnonzero(np.diff(ep)) + 1]
    ends = np.r_[starts[1:], n]
    s_of = np.repeat(starts, ends - starts); e_of = np.repeat(ends, ends - starts)
    i = np.arange(n)
    hist = np.maximum(s_of[:, None], i[:, None] - stride * np.arange(K - 1, -1, -1)[None])
    fut = np.minimum(e_of[:, None] - 1, i[:, None] + np.arange(H)[None])
    return hist, fut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="checkpoints/headswap/stageB_rollouts.npz")
    ap.add_argument("--clean-episodes", type=int, default=600)
    ap.add_argument("--hist", type=int, default=4)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--exec-steps", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(ROOT / a.data)
    keep = d["ep"] < a.clean_episodes
    O, A, ep = d["obs"][keep], d["act"][keep], d["ep"][keep]
    hist, fut = windows(ep, a.hist, a.stride, a.horizon)
    m = FlowDiT(O.shape[1], a.hist, A.shape[1], a.horizon).to(dev)
    m.obs_mean.copy_(torch.as_tensor(O.mean(0))); m.obs_std.copy_(torch.as_tensor(O.std(0) + 1e-3))
    Og, Ag = torch.as_tensor(O, device=dev), torch.as_tensor(A, device=dev)
    Hg, Fg = torch.as_tensor(hist, device=dev), torch.as_tensor(fut, device=dev)
    n_params = sum(p.numel() for p in m.parameters())
    print(json.dumps(dict(device=dev, pairs=int(len(O)), episodes=int(a.clean_episodes), params=n_params)), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    log, t0 = [], time.time()
    for it in range(1, a.steps + 1):
        idx = torch.randint(0, len(Og), (a.bs,), device=dev, generator=gen)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = m.loss(Og[Hg[idx]], Ag[Fg[idx]])
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        if it % 1000 == 0:
            log.append(dict(step=it, loss=float(loss), t=round(time.time() - t0, 1))); print(json.dumps(log[-1]), flush=True)
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_cfg=m.cfg, state_dict={k: v.cpu() for k, v in m.state_dict().items()},
                    stride=a.stride, exec_steps=a.exec_steps), out / "policy.pt")
    (out / "meta.json").write_text(json.dumps(dict(vars(a), params=n_params, pairs=int(len(O)), log=log,
                                                   wall_s=time.time() - t0, real_or_teleop_samples=0), indent=1))


if __name__ == "__main__":
    main()
