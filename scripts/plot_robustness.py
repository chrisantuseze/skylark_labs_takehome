"""Generalisation sweep and sim-to-real stress tests (diagnostics only; nothing is selected on them).

Reads results/sweep/*.json (configs/sweep.yaml) and results/stress/*.json, writes
results/plots/generalisation_sweep.png, results/plots/stress_tests.png and results/ROBUSTNESS.md.
"""
import json, math, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
COL = {"A": "#257de0", "B": "#00b894", "C": "#f2a600", "T": "#666666"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SWEEP = [("A", "stageA", "A: Dex3 source"), ("B", "stageB", "B: Revo2 retarget only"),
         ("C", "stageC_distilled", "C: + PPO residual (single distilled model)"), ("T", "teacher_revo2", "Revo2 scripted teacher")]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(INK2); ax.spines["bottom"].set_color(INK2); ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def succ(d, c):
    e = d[c]["episodes"]; k = sum(x["success"] for x in e)
    return 100 * k / len(e), len(e)


def main():
    md = ["# Robustness: generalisation sweep and sim-to-real stress tests", "",
          "Diagnostics only: no model was selected on these runs (selection uses `configs/validation.yaml`, DEVIATIONS L21).", ""]
    D = {k: json.loads((R / "sweep" / f"{f}.json").read_text())["configs"] for k, f, _ in SWEEP}
    yaws = [c for c in D["A"] if c.startswith("yaw_")]; xs = [c for c in D["A"] if c.startswith("x_")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, cs, conv, lab, tr in ((axs[0], yaws, lambda c: int(c[4:]), "object yaw (deg)", (-30, 30)),
                                  (axs[1], xs, lambda c: float(c[2:]), "object x (m)", (0.27, 0.37))):
        style(ax); ax.axvspan(*tr, color="#f2f2f2", zorder=0)
        ax.text(np.mean(tr), 104, "training range", ha="center", color=INK2, fontsize=8)
        for k, _, name in SWEEP:
            v = [succ(D[k], c)[0] for c in cs]
            ax.plot([conv(c) for c in cs], v, color=COL[k], lw=2, ls="--" if k == "T" else "-", marker="o", ms=4, label=name)
        ax.set_xlabel(lab, color=INK); ax.set_ylim(0, 110); ax.set_ylabel("task success (%)", color=INK)
    axs[0].set_title("Generalisation sweep (24 episodes per point)", color=INK, fontsize=10, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(R / "plots" / "generalisation_sweep.png", dpi=150); plt.close(fig)
    md += ["## Generalisation sweep (`configs/sweep.yaml`, 24 episodes per point)", "",
           "| setting | " + " | ".join(n for _, _, n in SWEEP) + " |", "|---|" + "---|" * len(SWEEP)]
    for c in yaws + xs:
        md.append(f"| {c} | " + " | ".join(f"{succ(D[k], c)[0]:.0f}" for k, _, _ in SWEEP) + " |")

    tests = [("_latency1", "+20 ms action latency"), ("_latency2", "+40 ms action latency"),
             ("_obj_noise0.005", "object position noise 5 mm"), ("_obj_bias0.01", "object position bias 1 cm")]
    stages = [("A", "stageA", "A: Dex3 source"), ("B", "stageB", "B: retarget only"), ("C", "stageC_distilled", "C: + PPO residual (single distilled model)")]
    nominal = {"A": "results/eval/stageA.json", "B": "results/eval/stageB_grasp_frame.json", "C": "results/eval/stageC_ppo_distilled.json"}
    cfgs = ["C1_nominal", "C2_pose_shift", "C5_heldout_pose"]
    md += ["", "## Stress tests (C1, C2, C5; 20 trials × 3 seeds each; mean success %)", "",
           "| Stage | none (test matrix) | " + " | ".join(n for _, n in tests) + " |", "|---|" + "---|" * (len(tests) + 1)]
    vals = {}
    for k, f, name in stages:
        nd = json.loads((ROOT / nominal[k]).read_text())["configs"]
        row = [np.mean([succ(nd, c)[0] for c in cfgs])]
        for t, _ in tests:
            d = json.loads((R / "stress" / f"{f}_{t}.json").read_text())["configs"]
            row.append(np.mean([succ(d, c)[0] for c in cfgs]))
        vals[k] = row
        md.append(f"| {name} | " + " | ".join(f"{v:.0f}" for v in row) + " |")
    fig, ax = plt.subplots(figsize=(9, 3.6)); style(ax)
    x = np.arange(len(tests) + 1); w = 0.27
    for i, (k, _, name) in enumerate(stages):
        ax.bar(x + (i - 1) * w, vals[k], w * 0.9, color=COL[k], label=name)
    ax.set_xticks(x, ["none"] + [n for _, n in tests], color=INK, fontsize=8); ax.set_ylim(0, 118)
    ax.set_ylabel("success, C1+C2+C5 (%)", color=INK)
    ax.set_title("Sim-to-real stress tests (evaluation only, nothing trained on them)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout(); fig.savefig(R / "plots" / "stress_tests.png", dpi=150); plt.close(fig)
    (R / "ROBUSTNESS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
