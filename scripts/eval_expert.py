"""Evaluate the scripted privileged expert (Stage 0 teacher) over a task configuration.

Runs N episodes in parallel worker processes (spawn context, one env per worker) and reports
success rate per object plus the failure phase distribution.

Usage:
  OMP_NUM_THREADS=1 python scripts/eval_expert.py --hand dex3 --config train --n 200 [--sample-params]
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_ENV = {}


def _episode(args):
    from envs.handover import HandoverEnv
    from policies.expert import HandoverExpert, rollout
    from policies.expert_markov import MarkovExpert
    hand, cfg, seed, sample, kind = args
    if hand not in _ENV:
        _ENV[hand] = HandoverEnv(hand)
    env = _ENV[hand]
    expert = (MarkovExpert if kind == "markov" else HandoverExpert)(env, rng=np.random.default_rng(seed + 777) if sample else None)
    info, _ = rollout(env, expert, seed, config=cfg)
    e = info["events"]
    return dict(seed=seed, obj=info["obj"], success=bool(info["success"]), phase=info["phase"],
                t=float(info["t"]), drop=e["dropped_phase"], retries=info["retries"],
                stage=info["expert_stage"])


def load_config(name: str) -> dict:
    m = yaml.safe_load((ROOT / "configs" / "eval_matrix.yaml").read_text())
    return m["train"] if name == "train" else m["configs"][name]


def run(hand: str, cfg: dict, seeds, sample: bool, procs: int = 48, kind: str = "stage"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with mp.get_context("spawn").Pool(procs) as p:
        return p.map(_episode, [(hand, cfg, s, sample, kind) for s in seeds])


def summarize(res) -> dict:
    by_obj = collections.defaultdict(list)
    for r in res:
        by_obj[r["obj"]].append(r)
    out = {"n": len(res), "success": float(np.mean([r["success"] for r in res]))}
    for o, rs in sorted(by_obj.items()):
        fails = collections.Counter(f"{r['phase']}{'/drop' if r['drop'] else ''}" for r in rs if not r["success"])
        out[o] = dict(n=len(rs), success=float(np.mean([r["success"] for r in rs])), failures=dict(fails))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default="dex3")
    ap.add_argument("--config", default="train")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--sample-params", action="store_true")
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--expert", default="stage", choices=["stage", "markov"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run(a.hand, load_config(a.config), range(a.seed0, a.seed0 + a.n), a.sample_params, a.procs, a.expert)
    summ = summarize(res)
    print(json.dumps(summ, indent=1))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(dict(summary=summ, episodes=res), indent=1))


if __name__ == "__main__":
    main()
