"""Train the frozen Stage 0 / Stage A source policy: Dex3 handover MLP via BC + DAgger.

  round 0  : N expert episodes (randomised expert parameters, DART action noise), BC on
             (obs, clean expert action)
  round k  : DAgger. Default (--mix takeover): the student drives for a random time, then the
             expert takes over; the expert-driven steps of successful episodes are aggregated and
             the student retrained (DEVIATIONS.md L12). 'step'/'switch' are the standard variants
             in which the expert labels every visited state (they degrade the student here)
  final    : evaluation over the training distribution; checkpoint + metadata (model card data)

Episode workers use the spawn context with one env each and single-threaded torch/BLAS.

Usage (reproduces dex3_source_v3; defaults = the frozen recipe):
  OMP_NUM_THREADS=1 python scripts/train_source.py --procs 26 --threads 8 --device cpu --out checkpoints/dex3_source_v3.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

_W = {}


def _worker_env(hand):
    if "env" not in _W:
        import torch
        torch.set_num_threads(1)
        from envs.handover import HandoverEnv
        _W["env"] = HandoverEnv(hand)
    return _W["env"]


def _worker_policy(path):
    if path is None:
        return None
    if _W.get("pol_path") != path:
        from policies.mlp import MLPPolicy
        _W["pol"], _W["pol_path"] = MLPPolicy.load(path), path
    return _W["pol"]


def episode(args):
    """One episode; the expert labels every visited state.
    mix='step':   each step executes the expert action with prob. beta, else the student's.
    mix='switch': the expert drives until a random step t_s ~ U[0, 400 beta], then the student
                  drives to the end (on-policy states in every phase, no per-step chattering).
    mix='takeover': the student drives until t_s ~ U[0, 350], then the expert takes over and
                  drives to the end; only the expert-driven steps of successful episodes are kept
                  (intervention-style DAgger: every label comes from an expert whose internal stage
                  is consistent with the trajectory it is executing)."""
    hand, cfg, seed, beta, noise, pol_path, mix = args
    from policies.expert import HandoverExpert
    env = _worker_env(hand)
    pol = _worker_policy(pol_path)
    rng = np.random.default_rng(seed + 31337)
    expert = HandoverExpert(env, rng=np.random.default_rng(seed + 777))
    obs, info = env.reset(seed=seed, options={"config": cfg})
    expert.reset()
    O, A = [], []
    done = False
    t, t_switch = 0, None
    if mix == "switch":
        t_switch = int(rng.uniform(0, 400 * beta))
    elif mix == "takeover":
        t_switch = int(rng.uniform(0, 350))
    keep = []
    while not done:
        a_exp = expert.act()
        O.append(obs); A.append(a_exp)
        if mix == "switch":
            student = pol is not None and t >= t_switch
        elif mix == "takeover":
            student = pol is not None and t < t_switch
        else:
            student = pol is not None and rng.random() >= beta
        keep.append(not (mix == "takeover" and student))
        t += 1
        if student:
            a = pol.act(obs)
        else:
            a = a_exp
        if noise > 0:
            a = np.clip(a + rng.normal(0, noise, a.shape), -1, 1)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
    O, A = np.asarray(O, np.float32), np.asarray(A, np.float32)
    if mix == "takeover":
        k = np.asarray(keep) if info["success"] else np.zeros(len(O), bool)
        O, A = O[k], A[k]
    return (O, A,
            dict(seed=seed, obj=info["obj"], success=bool(info["success"]), phase=info["phase"]))


def student_episode(args):
    hand, cfg, seed, pol_path = args
    env = _worker_env(hand)
    pol = _worker_policy(pol_path)
    obs, info = env.reset(seed=seed, options={"config": cfg})
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(pol.act(obs))
        done = term or trunc
    e = info["events"]
    return dict(seed=seed, obj=info["obj"], success=bool(info["success"]), phase=info["phase"],
                drop=e["dropped_phase"], t=float(info["t"]))


def collect(pool, hand, cfg, seeds, beta, noises, pol_path, mix="step"):
    jobs = [(hand, cfg, s, beta, noises[i % len(noises)], pol_path, mix) for i, s in enumerate(seeds)]
    res = pool.map(episode, jobs, chunksize=2)
    O = np.concatenate([r[0] for r in res]); A = np.concatenate([r[1] for r in res])
    return O, A, [r[2] for r in res]


def train_bc(O, A, epochs, init=None, hidden=(512, 512, 512), lr=1e-3, bs=4096, log=print, device="auto",
             seed=0, threads=32, mask=None, layout=None):
    import torch
    from policies.mlp import MLPPolicy
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if dev == "cpu":
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if init is not None:
        layout = init.layout
    pol = MLPPolicy(O.shape[1], A.shape[1], hidden, layout=layout).to(dev)
    if init is not None:
        pol.load_state_dict(init.state_dict())   # keeps init's normaliser: the weights depend on it
    else:
        pol.set_normalizer(O)
        if mask is not None:
            pol.obs_mask[:len(mask)].copy_(torch.as_tensor(mask, dtype=torch.float32))
    Ot, At = torch.as_tensor(O, device=dev), torch.as_tensor(A, device=dev)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-5)
    steps = epochs * max(1, len(O) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=dev).manual_seed(seed)
    n_val = max(1, len(O) // 20)
    perm = torch.randperm(len(O), device=dev, generator=g)
    val, tr = perm[:n_val], perm[n_val:]
    for ep in range(epochs):
        pol.train()
        idx = tr[torch.randperm(len(tr), device=dev, generator=g)]
        tot = 0.0
        for i in range(0, len(idx) - bs + 1, bs):
            b = idx[i:i + bs]
            loss = ((pol(Ot[b]) - At[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        if ep % 10 == 9 or ep == epochs - 1:
            pol.eval()
            with torch.no_grad():
                vl = ((pol(Ot[val]) - At[val]) ** 2).mean().item()
            log(f"    epoch {ep + 1:3d} train {tot / max(1, len(idx) // bs):.5f} val {vl:.5f}")
    pol.eval()
    return pol.cpu()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default="dex3")
    ap.add_argument("--out", default="checkpoints/dex3_source_v3.pt")
    ap.add_argument("--n0", type=int, default=1000, help="expert episodes in round 0")
    ap.add_argument("--n-dagger", type=int, default=800, help="episodes per DAgger round")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--procs", type=int, default=56)
    ap.add_argument("--device", default="auto", help="BC training device: auto | cpu | cuda")
    ap.add_argument("--mix", default="takeover", choices=["step", "switch", "takeover"], help="DAgger roll-in mixing")
    ap.add_argument("--warm-start", action="store_true", help="fine-tune the previous round's model (lr 3e-4)")
    ap.add_argument("--seed", type=int, default=0, help="BC initialisation / batching seed")
    ap.add_argument("--mask", default="arm_q,arm_qd", help="comma-separated obs groups (HandoverEnv.obs_layout) the policy ignores, "
                    "e.g. arm_q,arm_qd")
    ap.add_argument("--rel-features", action="store_true", help="append relative-pose features (policies/features.py)")
    ap.add_argument("--threads", type=int, default=32, help="torch CPU threads for BC")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from eval_expert import load_config
    cfg = load_config("train")
    out = ROOT / a.out
    work = out.parent / (out.stem + "_work")
    work.mkdir(parents=True, exist_ok=True)
    logf = open(work / "train_log.txt", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    from envs.handover import HandoverEnv
    L = HandoverEnv(a.hand).obs_layout()
    layout = {k: [v.start, v.stop] for k, v in L.items()} if a.rel_features else None
    groups = [g for g in a.mask.split(",") if g]
    mask = None
    if groups:
        mask = np.ones(L["phase_clock"].stop, np.float32)
        for g in groups:
            hit = [k for k in L if k == g or k in (f"right_{g}", f"left_{g}")]
            assert hit, f"unknown obs group {g}"
            for k in hit:
                mask[L[k]] = 0
    bc = dict(device=a.device, seed=a.seed, threads=a.threads, mask=mask, layout=layout)
    t0 = time.time()
    noises = [0.0, 0.03, 0.06, 0.1]
    history = []
    with mp.get_context("spawn").Pool(a.procs) as pool:
        log(f"round 0: {a.n0} expert episodes, DART noise {noises}")
        O, A, meta = collect(pool, a.hand, cfg, range(0, a.n0), 1.0, noises, None)
        log(f"  {len(O)} samples, expert success {np.mean([m['success'] for m in meta]):.3f}  ({time.time() - t0:.0f}s)")
        pol = train_bc(O, A, a.epochs, log=log, **bc)
        best = None
        for k in range(0, a.rounds + 1):
            ck = work / f"round{k}.pt"
            pol.save(ck, dict(round=k))
            ev = pool.map(student_episode, [(a.hand, cfg, 900_000 + s, str(ck)) for s in range(a.n_eval)], chunksize=2)
            sr = float(np.mean([e["success"] for e in ev]))
            history.append(dict(round=k, samples=int(len(O)), student_success=sr))
            log(f"  student after round {k}: success {sr:.3f}  ({time.time() - t0:.0f}s)")
            if best is None or sr > best[1]:
                best = (k, sr, int(len(O)), pol)
            if k == a.rounds:
                break
            beta = 0.5 ** (k + 1)
            log(f"round {k + 1}: DAgger ({a.mix} mixing), {a.n_dagger} episodes, beta {beta:.3f}")
            O2, A2, meta2 = collect(pool, a.hand, cfg, range(100_000 * (k + 1), 100_000 * (k + 1) + a.n_dagger), beta,
                                    [0.0, 0.03], str(ck), a.mix)
            log(f"  roll-in success {np.mean([m['success'] for m in meta2]):.3f}")
            O, A = np.concatenate([O, O2]), np.concatenate([A, A2])
            log(f"  +{len(O2)} samples -> {len(O)}")
            if a.warm_start:
                pol = train_bc(O, A, max(10, a.epochs // 2), init=pol, lr=3e-4, log=log, **dict(bc, mask=None))
            else:
                pol = train_bc(O, A, a.epochs, log=log, **bc)
    sel_round, sr, n_sel, pol = best
    log(f"  selected round {sel_round} (success {sr:.3f} on training-distribution seeds 900000+)  ({time.time() - t0:.0f}s)")

    data_hash = hashlib.sha256(O[:n_sel].tobytes() + A[:n_sel].tobytes()).hexdigest()
    np.savez_compressed(work / "dataset.npz", obs=O, act=A)
    from envs.handover import CONTROL_DT, HandoverEnv
    env = HandoverEnv(a.hand)
    meta = dict(
        name=out.stem, embodiment=f"Unitree G1_29DoF (fixed base) + {a.hand}", hand=a.hand,
        obs_dim=int(O.shape[1]), act_dim=int(A.shape[1]), control_hz=int(round(1 / CONTROL_DT)),
        action_layout=dict(per_side=["dpos(3) x MAX_DPOS", "drot(3) x MAX_DROT", f"hand targets({env.n_hand}) in [-1,1]"],
                           sides=["right", "left"]),
        task="bimanual handover: right hand picks bar from stand, hands over to left, left places on target stand",
        train_config=cfg, method="BC + DAgger from privileged scripted expert (policies/expert.py)",
        rounds=a.rounds, selected_round=sel_round, n_expert_episodes=a.n0, n_dagger_episodes_per_round=a.n_dagger,
        dagger_mix=a.mix, warm_start=a.warm_start, bc_seed=a.seed, obs_mask_groups=groups,
        rel_features=a.rel_features,
        dart_noise=noises, samples=n_sel, data_sha256=data_hash, history=history,
        selection=f"best of rounds 0-{a.rounds} by student success on {a.n_eval} training-distribution "
                  "episodes (seeds 900000+, disjoint from the evaluation-matrix seeds)",
        git_commit=git_rev(), frozen=True)
    h = pol.save(out, meta)
    log(f"saved {out} sha256 {h}")


if __name__ == "__main__":
    main()
