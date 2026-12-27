"""Full-DiT variant: train a Dex3 source policy as a chunked flow-matching DiT (policies/chunk_dit.py).

Same recipe as the MLP source (scripts/train_source.py), so the two sources differ only in architecture:
  round 0  1000 scripted-expert episodes with DART action noise; BC on the clean expert actions
  round k  intervention-style DAgger: the DiT drives for t ~ U[0, 350] steps, then the expert takes over;
           only the expert-driven steps of successful episodes are added (DEVIATIONS L12)
  select   the round with the best student success on 300 training-distribution episodes (seeds 900000+)
The DiT reads the current observation (history did not help in the Stage B cloning probe), predicts 16
actions and executes 8. Arm joint positions and velocities are masked, as in the MLP source.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 \
      python scripts/train_source_dit.py --out checkpoints/dex3_source_dit.pt
"""
from __future__ import annotations

import argparse
import hashlib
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
_W = {}


def _env(hand):
    if "env" not in _W:
        import torch
        torch.set_num_threads(1)
        from envs.handover import HandoverEnv
        _W["env"] = HandoverEnv(hand)
    return _W["env"]


def _student(path):
    if path is None:
        return None
    if _W.get("pol_path") != path:
        from policies.chunk_dit import DiTSource
        _W["pol"], _W["pol_path"] = DiTSource(path), path
    return _W["pol"]


def episode(args):
    """Expert episode (pol_path None) or takeover-DAgger episode with the DiT student driving first."""
    hand, cfg, seed, noise, pol_path = args
    from policies.expert import HandoverExpert
    env, pol = _env(hand), _student(pol_path)
    rng = np.random.default_rng(seed + 31337)
    expert = HandoverExpert(env, rng=np.random.default_rng(seed + 777))
    obs, info = env.reset(seed=seed, options={"config": cfg})
    expert.reset()
    if pol is not None:
        pol.reset(seed)
    t_switch = int(rng.uniform(0, 350)) if pol is not None else 0
    O, A, keep, t, done = [], [], [], 0, False
    while not done:
        a_exp = expert.act()
        student = pol is not None and t < t_switch
        O.append(obs); A.append(a_exp); keep.append(not student)
        a = pol.act(obs) if student else a_exp
        if noise > 0:
            a = np.clip(a + rng.normal(0, noise, a.shape), -1, 1)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        t += 1
    O, A = np.asarray(O, np.float32), np.asarray(A, np.float32)
    k = np.asarray(keep) if (pol is None or info["success"]) else np.zeros(len(O), bool)
    if pol is None and not info["success"]:
        k = np.ones(len(O), bool)                 # round 0 keeps every expert episode, as the MLP recipe does
    return O[k], A[k], bool(info["success"])


def student_episode(args):
    hand, cfg, seed, pol_path = args
    env, pol = _env(hand), _student(pol_path)
    obs, info = env.reset(seed=seed, options={"config": cfg})
    pol.reset(seed)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(pol.act(obs))
        done = term or trunc
    return bool(info["success"])


def collect(pool, hand, cfg, seeds, noises, pol_path):
    res = pool.map(episode, [(hand, cfg, s, noises[i % len(noises)], pol_path) for i, s in enumerate(seeds)], chunksize=2)
    res_k = [r for r in res if len(r[0])]
    return [r[0] for r in res_k], [r[1] for r in res_k], float(np.mean([r[2] for r in res]))


def train(eps_O, eps_A, mask, steps, init=None, log=print, lr=3e-4, bs=1024, seed=0):
    import torch
    from policies.chunk_dit import FlowDiT
    from train_dit_clone import windows
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    O = np.concatenate(eps_O); A = np.concatenate(eps_A)
    ep = np.concatenate([np.full(len(o), i) for i, o in enumerate(eps_O)])
    hist, fut = windows(ep, 1, 1, 16)
    m = FlowDiT(O.shape[1], 1, A.shape[1], 16).to(dev)
    if init is not None:
        m.load_state_dict(init)
    else:
        m.obs_mean.copy_(torch.as_tensor(O.mean(0))); m.obs_std.copy_(torch.as_tensor(O.std(0) + 1e-3))
        m.obs_mask.copy_(torch.as_tensor(mask))
    Og, Ag = torch.as_tensor(O, device=dev), torch.as_tensor(A, device=dev)
    Hg, Fg = torch.as_tensor(hist, device=dev), torch.as_tensor(fut, device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=dev).manual_seed(seed)
    for it in range(1, steps + 1):
        idx = torch.randint(0, len(Og), (bs,), device=dev, generator=gen)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = m.loss(Og[Hg[idx]], Ag[Fg[idx]])
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        if it % 5000 == 0:
            log(f"    step {it} loss {float(loss):.5f}")
    return m.cfg, {k: v.cpu() for k, v in m.state_dict().items()}, int(len(O))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default="dex3")
    ap.add_argument("--out", default="checkpoints/dex3_source_dit.pt")
    ap.add_argument("--n0", type=int, default=1000)
    ap.add_argument("--n-dagger", type=int, default=800)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps0", type=int, default=40_000)
    ap.add_argument("--steps-dagger", type=int, default=20_000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--procs", type=int, default=48)
    a = ap.parse_args()
    import torch
    from eval_expert import load_config
    from envs.handover import CONTROL_DT, HandoverEnv
    cfg = load_config("train")
    out = ROOT / a.out
    work = out.parent / (out.stem + "_work"); work.mkdir(parents=True, exist_ok=True)
    logf = open(work / "train_log.txt", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    L = HandoverEnv(a.hand).obs_layout()
    mask = np.ones(L["phase_clock"].stop, np.float32)
    for g in ("arm_q", "arm_qd"):
        for k in (f"right_{g}", f"left_{g}"):
            mask[L[k]] = 0
    noises = [0.0, 0.03, 0.06, 0.1]
    t0, history, best = time.time(), [], None

    def save(path, mcfg, sd, extra):
        torch.save(dict(model_cfg=mcfg, state_dict=sd, stride=1, exec_steps=8, meta=dict(hand=a.hand, **extra)), path)

    with mp.get_context("spawn").Pool(a.procs) as pool:
        log(f"round 0: {a.n0} expert episodes, DART noise {noises}")
        EO, EA, s0 = collect(pool, a.hand, cfg, range(0, a.n0), noises, None)
        log(f"  {sum(map(len, EO))} samples, expert success {s0:.3f}  ({time.time() - t0:.0f}s)")
        mcfg, sd, n = train(EO, EA, mask, a.steps0, log=log)
        for k in range(a.rounds + 1):
            ck = work / f"round{k}.pt"
            save(ck, mcfg, sd, dict(round=k))
            ev = pool.map(student_episode, [(a.hand, cfg, 900_000 + s, str(ck)) for s in range(a.n_eval)], chunksize=2)
            sr = float(np.mean(ev))
            history.append(dict(round=k, samples=n, student_success=sr))
            log(f"  student after round {k}: success {sr:.3f}  ({time.time() - t0:.0f}s)")
            if best is None or sr > best[1]:
                best = (k, sr, n, sd)
            if k == a.rounds:
                break
            log(f"round {k + 1}: takeover DAgger, {a.n_dagger} episodes")
            DO, DA, rs = collect(pool, a.hand, cfg, range(100_000 * (k + 1), 100_000 * (k + 1) + a.n_dagger), [0.0, 0.03], str(ck))
            EO += DO; EA += DA
            log(f"  roll-in success {rs:.3f}; +{sum(map(len, DO))} samples -> {sum(map(len, EO))}")
            mcfg, sd, n = train(EO, EA, mask, a.steps_dagger, init=sd, lr=1.5e-4, log=log)
    k, sr, n, sd = best
    log(f"  selected round {k} (success {sr:.3f})  ({time.time() - t0:.0f}s)")
    meta = dict(name=out.stem, embodiment=f"Unitree G1_29DoF (fixed base) + {a.hand}", obs_dim=int(L["phase_clock"].stop),
                act_dim=26, control_hz=int(round(1 / CONTROL_DT)), architecture="flow-matching DiT, 4 blocks x 256, "
                "action chunk 16, execute 8, 10 Euler steps", task="bimanual handover", train_config=cfg,
                method="BC + takeover DAgger from the scripted expert (same recipe as dex3_source_v3)",
                selected_round=k, history=history, obs_mask_groups=["arm_q", "arm_qd"], samples=n, frozen=True,
                wall_s=time.time() - t0)
    save(out, mcfg, sd, meta)
    (out.with_suffix(".json")).write_text(json.dumps(dict(meta, sha256=hashlib.sha256(out.read_bytes()).hexdigest()), indent=1))
    log(f"saved {out}")


if __name__ == "__main__":
    main()
