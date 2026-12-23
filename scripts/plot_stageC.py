"""M5 plots: (a) training-distribution success per DAgger round vs teacher episodes, residual on the
frozen source vs from-scratch BC; (b) evaluation-matrix mean success vs teacher-episode budget."""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
S = json.loads((ROOT / "results" / "stageC_summary.json").read_text())["success"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a in ax:
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.spines["left"].set_color(INK2); a.spines["bottom"].set_color(INK2); a.tick_params(colors=INK2)
    a.grid(axis="y", color="#e6e6e6", lw=0.8); a.set_axisbelow(True); a.set_ylim(0, 100)
# (a) per-round curves; x = teacher-labelled episodes collected so far (600 + 600 per round)
for i, d in enumerate(["revo2_residual_bc", "revo2_residual_bc_s1", "revo2_residual_bc_s2"]):
    h = json.loads((ROOT / "checkpoints" / "experiments" / d / "meta.json").read_text())["history"]
    ax[0].plot([600 * (r["round"] + 1) for r in h], [100 * r["success"] for r in h], color=BLUE, lw=2, marker="o", ms=8,
               mec="white", mew=1.5, label="residual on frozen source" if i == 0 else None)
for i, f in enumerate(["revo2_scratch_bc.json", "revo2_scratch_bc_s1.json"]):
    h = json.loads((ROOT / "checkpoints" / "experiments" / f).read_text())["history"]
    ax[0].plot([600 * (r["round"] + 1) for r in h], [100 * r["student_success"] for r in h], color=ORANGE, lw=2, marker="s",
               ms=8, mec="white", mew=1.5, label="Revo2 BC from scratch" if i == 0 else None)
ax[0].axhline(78, color=INK2, lw=1, ls="--"); ax[0].text(620, 80, "teacher 78%", color=INK2, fontsize=9)
ax[0].set_xlabel("teacher-labelled episodes", color=INK); ax[0].set_ylabel("success, training distribution (%)", color=INK)
ax[0].set_title("(a) DAgger rounds, 600 episodes each", color=INK, fontsize=10, loc="left")
ax[0].legend(frameon=False, fontsize=9, loc="lower right")
# (b) budget sweep, mean over C1-C5
bud = [50 * 3, 150 * 3, 600 * 4]
res = [S["Low data: residual, 50 ep/round"]["mean"], S["Low data: residual, 150 ep/round"]["mean"], S["Comparison: teacher residual DAgger, chain_contact base (3 seeds)"]["mean"]]
scr = [S["Low data: scratch, 50 ep/round"]["mean"], S["Low data: scratch, 150 ep/round"]["mean"], S["Baseline: Revo2 BC from scratch (2 seeds)"]["mean"]]
for y, c, m, lab in [(res, BLUE, "o", "residual on frozen source"), (scr, ORANGE, "s", "Revo2 BC from scratch")]:
    ax[1].plot(bud, [100 * v for v in y], color=c, lw=2, marker=m, ms=8, mec="white", mew=1.5, label=lab)
    ax[1].annotate(f"{100 * y[-1]:.0f}%", (bud[-1], 100 * y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax[1].annotate(f"{100 * y[1]:.0f}%", (bud[1], 100 * y[1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
ax[1].set_xscale("log"); ax[1].set_xticks(bud); ax[1].set_xticklabels([str(b) for b in bud]); ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1].set_xlabel("teacher-labelled episodes (total)", color=INK); ax[1].set_ylabel("mean success, C1–C5 (%)", color=INK)
ax[1].set_title("(b) data budget, evaluation matrix", color=INK, fontsize=10, loc="left")
ax[1].legend(frameon=False, fontsize=9, loc="upper left")
fig.text(0.01, 0.005, "0 real or teleoperation samples. (a) 200 episodes per point; (b) 750 episodes per policy (full budget: 3 / 2 seeds pooled).",
         color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ROOT / "results" / "plots" / "stageC_m5.png", dpi=150)
