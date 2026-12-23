"""How much of the Stage C action is the source policy's (assignment item 1.5).

Runs a residual agent on the evaluation configurations and, at every step, compares the executed
action a with the retargeted source action a_src (the Stage B action in the same state):
  correction share   = mean |a - a_src| / mean |a|           (0 = pure source)
  steps preserved    = fraction of steps with max |a - a_src| < 0.05 on every action dimension
  arm / hand split   = the correction share separately for palm and finger commands
Writes results/preservation/preservation_<label>.json.

Usage: OMP_NUM_THREADS=1 python scripts/preservation.py --residual checkpoints/revo2_adapter_s0 --label adapter_s0
"""
import argparse, json, multiprocessing as mp, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
_W = {}


def run(args):
    resdir, cfg, seed, akw = args
    import numpy as np
    from envs.handover import HandoverEnv
    akw = dict(akw)
    from policies.residual import ResidualAgent, ResidualBCAgent
    if "env" not in _W:
        _W["env"] = HandoverEnv("revo2")
        cls = ResidualAgent if akw.pop("ppo", False) else ResidualBCAgent
        _W["ag"] = cls("revo2", str(ROOT / "checkpoints/dex3_source_v3.pt"), residual=[str(ROOT / d) for d in resdir.split(",")] if "," in resdir else str(ROOT / resdir), **akw)
    env, ag = _W["env"], _W["ag"]
    obs, _ = env.reset(seed=seed, options={"config": cfg}); ag.reset(env)
    n = env.n_hand; palm = np.r_[0:6, 6 + n:12 + n]; hand = np.r_[6:6 + n, 12 + n:12 + 2 * n]
    D, A, done = [], [], False
    while not done:
        a = ag.act(obs); d = a - np.clip(ag.last_base, -1, 1)
        D.append(np.abs(d)); A.append(np.abs(a))
        obs, _, te, tr, info = env.step(a); done = te or tr
    D, A = np.array(D), np.array(A)
    return dict(share=D.sum() / A.sum(), palm=D[:, palm].sum() / A[:, palm].sum(), hand=D[:, hand].sum() / A[:, hand].sum(),
                kept=float((D.max(1) < 0.05).mean()), success=bool(info["success"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--trials", type=int, default=20); ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--agent-kw", default="{}", help='JSON; {"ppo": true, ...} for a PPO residual')
    a = ap.parse_args()
    import numpy as np, yaml
    M = yaml.safe_load((ROOT / "configs" / "eval_matrix.yaml").read_text())
    jobs = [(a.residual, M["configs"][c], 1_000_000 + i, json.loads(a.agent_kw)) for c in M["configs"] for i in range(a.trials)]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        r = pool.map(run, jobs, chunksize=1)
    out = {k: float(np.mean([x[k] for x in r])) for k in ("share", "palm", "hand", "kept", "success")}
    out.update(label=a.label, residual=a.residual, episodes=len(r))
    (ROOT / "results" / "preservation" / f"preservation_{a.label}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
