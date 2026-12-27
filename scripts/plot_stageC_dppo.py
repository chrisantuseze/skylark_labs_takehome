"""M5: Stage C (DPPO) learning curves, training success and validation success per training seed.
Reads checkpoints/revo2_dit_dppo_tdit[_s1]/stdout.txt; writes results/plots/stageC_dppo_curve.png."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = ["#257de0", "#f47230", "#00b894"]
runs = [("seed 0 (released)", "revo2_dit_dppo_tdit"), ("seed 1", "revo2_dit_dppo_tdit_s1")]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax in axs:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=INK2)
for i, (name, d) in enumerate(runs):
    f = ROOT / "checkpoints" / d / "stdout.txt"
    if not f.exists():
        continue
    R = [json.loads(l) for l in f.read_text().splitlines() if l.startswith("{") and '"steps"' in l]
    if not R:
        continue
    st = np.array([r["steps"] for r in R]) / 1e6; sc = np.array([r["success"] for r in R]) * 100
    k = 15; sm = np.convolve(sc, np.ones(k) / k, mode="valid")
    axs[0].plot(st[k - 1:], sm, color=COL[i], lw=1.8, label=name)
    V = [(r["steps"] / 1e6, 100 * np.mean(r["val"])) for r in R if "val" in r]
    if V:
        axs[1].plot(*zip(*V), color=COL[i], lw=1.6, marker="o", ms=3, label=name)
axs[0].set_title("training rollouts (moving average)", color=INK, fontsize=10, loc="left")
axs[1].set_title("validation V1 + V2 (selection set)", color=INK, fontsize=10, loc="left")
for ax in axs:
    ax.set_xlabel("simulated control steps (M)", color=INK); ax.set_xlim(0, 10.2)
axs[0].set_ylabel("task success (%)", color=INK); axs[0].set_ylim(0, 100)
axs[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); out = ROOT / "results" / "plots" / "stageC_dppo_curve.png"; fig.savefig(out, dpi=150); plt.close(fig); print(out)
