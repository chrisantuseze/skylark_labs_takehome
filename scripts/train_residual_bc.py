"""Stage C (variant): residual trained by DAgger from the privileged Revo2 expert.

The frozen Dex3 source policy runs through the retargeting layer (Stage B); a residual MLP on top
learns  r* = (a_expert - a_base) / scale  where a_expert is the Revo2 scripted expert's action
(policies/expert.py with the Revo2 aperture chain; reference controller, 100% on C1) and a_base the
retargeted source action. Rounds follow the source-policy recipe (DEVIATIONS.md L12):
  round 0   the expert drives (DART noise), every step labelled
  round k   intervention DAgger: base + residual drives for a random time, the expert takes over;
            the expert-driven steps of successful episodes are added
Training distribution = 'train' (held-out object and pose excluded). 0 real or teleop samples.

Usage: OMP_NUM_THREADS=1 python scripts/train_residual_bc.py --out checkpoints/experiments/revo2_residual_bc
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

# residual bound: action = clip(base + scale * r), r in [-1, 1]; scale 1 lets the residual override the
# source anywhere, a small scale keeps the action within +-scale of the source action (--scale)
_W = {}


def _setup(source, rkw):
    if "env" not in _W:
        import torch
        torch.set_num_threads(1)
        from envs.handover import SIDES, HandoverEnv
        from policies.mlp import MLPPolicy
        from policies.retarget import Retargeter
        env = HandoverEnv("revo2")
        _W.update(env=env, rt=Retargeter(env, **rkw), src=MLPPolicy.load(source))
        L = env.obs_layout()
        _W["extra"] = [L[f"{s}_{k}"] for s in SIDES for k in ("hand_q", "touch")]
        n = env.n_hand
        _W["hand_dims"] = np.r_[[0.0] * 6, [1.0] * n, [0.0] * 6, [1.0] * n].astype(np.float32)
    return _W


def _limit(r, W, only):
    return r * W["hand_dims"] if only == "hand" else r


def _res_obs(W, obs):
    o_src = W["rt"].obs_to_source(obs)
    a_src = W["src"].act(o_src)
    base = W["rt"].action_to_target(a_src)
    ro = np.concatenate([o_src, a_src] + [obs[sl] for sl in W["extra"]]).astype(np.float32)
    return ro, base


def episode(args):
    source, rkw, cfg, seed, noise, res_path, takeover = args
    rkw = dict(rkw); SCALE = rkw.pop("_scale", 1.0); ONLY = rkw.pop("_only", None)
    from policies.expert import HandoverExpert
    W = _setup(source, rkw)
    env, rt = W["env"], W["rt"]
    res = None
    if res_path:
        if W.get("res_path") != res_path:
            from policies.mlp import MLPPolicy
            W["res"], W["res_path"] = MLPPolicy.load(res_path), res_path
        res = W["res"]
    rng = np.random.default_rng(seed + 31337)
    ex = HandoverExpert(env, rng=np.random.default_rng(seed + 777))
    obs, info = env.reset(seed=seed, options={"config": cfg})
    ex.reset(); rt.reset()
    t_switch = int(rng.uniform(0, 350)) if (takeover and res is not None) else 0
    O, Y, keep = [], [], []
    done, t = False, 0
    while not done:
        a_exp = ex.act()
        ro, base = _res_obs(W, obs)
        y = np.clip((a_exp - base) / SCALE, -1, 1)
        if ONLY == "hand":
            y = y * W["hand_dims"]
        O.append(ro); Y.append(y)
        student = res is not None and t < t_switch
        keep.append(not student)
        a = np.clip(base + SCALE * _limit(res.act(ro), W, ONLY), -1, 1) if student else a_exp
        if noise > 0:
            a = np.clip(a + rng.normal(0, noise, a.shape), -1, 1)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        t += 1
    O, Y = np.asarray(O, np.float32), np.asarray(Y, np.float32)
    k = np.asarray(keep) & bool(info["success"]) if takeover else np.ones(len(O), bool)
    return O[k], Y[k], bool(info["success"]), t


def student_episode(args):
    source, rkw, cfg, seed, res_path = args
    rkw = dict(rkw); SCALE = rkw.pop("_scale", 1.0); ONLY = rkw.pop("_only", None)
    from policies.mlp import MLPPolicy
    W = _setup(source, rkw)
    env, rt = W["env"], W["rt"]
    if W.get("res_path") != res_path:
        W["res"], W["res_path"] = MLPPolicy.load(res_path), res_path
    obs, info = env.reset(seed=seed, options={"config": cfg})
    rt.reset()
    done, mags = False, []
    while not done:
        ro, base = _res_obs(W, obs)
        r = _limit(W["res"].act(ro), W, ONLY)
        mags.append(float(np.abs(SCALE * r).mean()))
        obs, _, te, tr, info = env.step(np.clip(base + SCALE * r, -1, 1))
        done = te or tr
    return bool(info["success"]), float(np.mean(mags)), len(mags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="checkpoints/dex3_source_v3.pt")
    ap.add_argument("--mode", default="chain")
    ap.add_argument("--contact-aware", action="store_true", default=True)
    ap.add_argument("--grasp-frame", action="store_true", help="grasp-frame retargeting (policies/retarget.py)")
    ap.add_argument("--scale", type=float, default=1.0, help="residual bound, in action units")
    ap.add_argument("--hidden", default="512,512,512", help="residual MLP widths")
    ap.add_argument("--only", default=None, choices=[None, "hand"], help="'hand': correct finger commands only; "
                    "arm / palm commands stay exactly the source's")
    ap.add_argument("--n0", type=int, default=600)
    ap.add_argument("--n-dagger", type=int, default=600)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="checkpoints/experiments/revo2_residual_bc")
    ap.add_argument("--mask", default="", help="comma-separated source-obs groups (Dex3 layout) the residual ignores, "
                    "e.g. arm_q,arm_qd")
    ap.add_argument("--rel-features", action="store_true", help="append palm-frame relative-pose features (policies/features.py)")
    ap.add_argument("--seed", type=int, default=0, help="episode-seed offset and BC initialisation seed")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from eval_expert import load_config
    from train_source import train_bc
    cfg = load_config("train")
    src = str(ROOT / a.source)
    rkw = dict(mode=a.mode, contact_aware=a.contact_aware)
    if a.grasp_frame:
        rkw["grasp_frame"] = True
    hidden = tuple(int(x) for x in a.hidden.split(","))
    SCALE = a.scale
    wkw = dict(rkw, _scale=SCALE, _only=a.only)       # what the workers get
    out = ROOT / a.out
    mask, groups, layout = None, [g for g in a.mask.split(",") if g], None
    from envs.handover import SIDES, HandoverEnv
    L = HandoverEnv("dex3").obs_layout()
    if a.rel_features:              # slices refer to the source-observation prefix of the residual input
        layout = {k: [v.start, v.stop] for k, v in L.items()}
    if groups:
        mask = np.ones(L["phase_clock"].stop, np.float32)
        for g in groups:
            for k in ([f"{s}_{g}" for s in SIDES] if f"right_{g}" in L else [g]):
                mask[L[k]] = 0
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.txt", "a")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    t0, hist, steps_sim, n_eps = time.time(), [], 0, 0
    with mp.get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(episode, [(src, wkw, cfg, a.seed * 10_000_000 + s, [0.0, 0.03, 0.06, 0.1][s % 4], None, False) for s in range(a.n0)],
                       chunksize=2)
        O = np.concatenate([r[0] for r in res]); Y = np.concatenate([r[1] for r in res])
        steps_sim += sum(r[3] for r in res); n_eps += a.n0
        log(f"round 0: {a.n0} expert episodes, {len(O)} samples, expert success {np.mean([r[2] for r in res]):.3f} ({time.time() - t0:.0f}s)")
        best = None
        for k in range(a.rounds + 1):
            pol = train_bc(O, Y, a.epochs, hidden=hidden, device="cpu", seed=a.seed, threads=a.threads, log=log, mask=mask, layout=layout)
            ck = out / f"round{k}.pt"
            pol.save(ck, dict(round=k, hand="revo2", kind="residual_bc", scale=SCALE, only=a.only, retarget=rkw, source=a.source, mask=groups, rel_features=a.rel_features))
            ev = pool.map(student_episode, [(src, wkw, cfg, 900_000 + s, str(ck)) for s in range(a.n_eval)], chunksize=2)
            sr, mag = float(np.mean([e[0] for e in ev])), float(np.mean([e[1] for e in ev]))
            steps_sim += sum(e[2] for e in ev); n_eps += a.n_eval   # selection rollouts count as simulation too
            hist.append(dict(round=k, samples=int(len(O)), success=sr, mean_abs_residual=mag, sim_steps=steps_sim, episodes=n_eps,
                             wall_s=round(time.time() - t0)))
            log(f"  residual after round {k}: success {sr:.3f}, mean |residual| {mag:.3f} ({time.time() - t0:.0f}s)")
            if best is None or sr > best[1]:
                best = (k, sr)
            if k == a.rounds:
                break
            res = pool.map(episode, [(src, wkw, cfg, a.seed * 10_000_000 + 100_000 * (k + 1) + s, [0.0, 0.03][s % 2], str(ck), True)
                                     for s in range(a.n_dagger)], chunksize=2)
            O2 = np.concatenate([r[0] for r in res]); Y2 = np.concatenate([r[1] for r in res])
            steps_sim += sum(r[3] for r in res); n_eps += a.n_dagger
            log(f"round {k + 1}: takeover DAgger, {a.n_dagger} episodes, success {np.mean([r[2] for r in res]):.3f}, +{len(O2)} samples")
            O, Y = np.concatenate([O, O2]), np.concatenate([Y, Y2])
    k, sr = best
    import shutil
    shutil.copy(out / f"round{k}.pt", out / "residual.pt")
    shutil.copy(out / f"round{k}.json", out / "residual.json")
    meta = dict(kind="residual_bc", source=a.source, retarget=rkw, scale=SCALE, only=a.only, obs_mask_groups=groups, selected_round=k, history=hist,
                teacher="Revo2 scripted expert (policies/expert.py, HAND_GRASP['revo2'])",
                real_or_teleop_samples=0, sim_steps=steps_sim, sim_episodes=n_eps, train_config="train (held-out object and pose excluded)",
                wall_s=time.time() - t0)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"selected round {k} ({sr:.3f})")


if __name__ == "__main__":
    main()
