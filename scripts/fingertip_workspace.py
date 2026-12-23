"""Fingertip workspace of Dex3-1 vs Revo2 in the palm frame (morphology-gap figure).

Samples each hand's joint space uniformly (couplings applied by the kinematics) and plots
fingertip positions in the palm frame: side view (forward vs depth below the palm) and front
view (width vs depth). Right hand; the palm frame is the same for both embodiments.

Usage: python scripts/fingertip_workspace.py  -> results/analysis/fingertip_workspace.png (+ .json stats)
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.handover import FINGERS, HandoverEnv  # noqa: E402

COLORS = {"thumb": "#d62728", "index": "#1f77b4", "middle": "#2ca02c", "ring": "#9467bd", "pinky": "#8c564b"}


def sample(hand: str, n: int = 4000, seed: int = 0) -> dict[str, np.ndarray]:
    env = HandoverEnv(hand)
    m = env.model
    d = mujoco.MjData(m)
    s = "right"
    r = m.actuator_ctrlrange[env.hand_act[s]]
    # coupled (mimic) joints: set from their source so the kinematics are consistent
    eqs = [(m.jnt_qposadr[m.eq_obj1id[e]], m.jnt_qposadr[m.eq_obj2id[e]], m.eq_data[e][:2])
           for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT]
    rng = np.random.default_rng(seed)
    pts = {f: [] for f in FINGERS[hand]}
    for _ in range(n):
        d.qpos[env.hand_qadr[s]] = rng.uniform(r[:, 0], r[:, 1])
        for dep, src, (off, mult) in eqs:
            d.qpos[dep] = off + mult * d.qpos[src]
        mujoco.mj_kinematics(m, d)
        pp = d.site_xpos[env.palm_sid[s]]
        R = d.site_xmat[env.palm_sid[s]].reshape(3, 3)
        for f, sid in zip(FINGERS[hand], env.tip_sid[s]):
            pts[f].append(R.T @ (d.site_xpos[sid] - pp))
    env.close()
    return {f: np.array(v) for f, v in pts.items()}


def main():
    data = {h: sample(h) for h in ("dex3", "revo2")}
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex="col", sharey=True)
    stats = {}
    for row, hand in enumerate(("dex3", "revo2")):
        stats[hand] = {}
        for f, p in data[hand].items():
            # palm frame: x = forward (finger direction), y = palm normal (depth), z = hand width
            axes[row, 0].scatter(p[:, 0] * 100, p[:, 1] * 100, s=1, alpha=0.25, c=COLORS[f], label=f)
            axes[row, 1].scatter(p[:, 2] * 100, p[:, 1] * 100, s=1, alpha=0.25, c=COLORS[f])
            stats[hand][f] = dict(max_reach_cm=float(np.linalg.norm(p, axis=1).max() * 100),
                                  max_depth_cm=float(p[:, 1].max() * 100),
                                  forward_range_cm=[float(p[:, 0].min() * 100), float(p[:, 0].max() * 100)])
        axes[row, 0].set_ylabel(f"{hand}\ndepth below palm (cm)")
        axes[row, 0].legend(markerscale=8, loc="lower right", fontsize=8)
    for ax in axes.flat:
        ax.invert_yaxis(); ax.grid(alpha=0.3); ax.set_aspect("equal")
    axes[0, 0].set_title("side view"); axes[0, 1].set_title("front view")
    axes[1, 0].set_xlabel("forward (cm)"); axes[1, 1].set_xlabel("hand width (cm)")
    fig.suptitle("Fingertip workspace in the palm frame: Dex3-1 (top) vs Revo2 (bottom)")
    fig.tight_layout()
    out = ROOT / "results" / "analysis" / "fingertip_workspace.png"
    fig.savefig(out, dpi=120)
    (ROOT / "results" / "analysis" / "fingertip_workspace.json").write_text(json.dumps(stats, indent=2))
    print("wrote", out)
    for h, st in stats.items():
        print(h, {f: (round(v["max_reach_cm"], 1), round(v["max_depth_cm"], 1)) for f, v in st.items()})


if __name__ == "__main__":
    main()
