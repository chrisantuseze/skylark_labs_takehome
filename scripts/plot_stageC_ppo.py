"""M5 learning curve of the final Stage C (PPO residual on the grasp-frame base): success of the
training rollouts (training distribution, with exploration noise) vs simulated env steps."""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
BLUE, INK, INK2 = "#257de0", "#191919", "#666666"
fig, ax = plt.subplots(figsize=(7, 3.8))
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.spines["left"].set_color(INK2); ax.spines["bottom"].set_color(INK2); ax.tick_params(colors=INK2)
ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.set_ylim(0, 100)
for i in range(3):
    f = ROOT / "checkpoints" / f"revo2_gf_ppo_s{i}" / "curve.json"
    if not f.exists():
        continue
    c = json.loads(f.read_text())
    x = np.array([r["steps"] for r in c]) / 1e6; y = np.array([r["success"] for r in c]) * 100
    k = 10; ys = np.convolve(y, np.ones(k) / k, mode="valid")          # 10-rollout moving average
    ax.plot(x[k - 1:], ys, color=BLUE, lw=2 if i == 0 else 1.4, alpha=1.0 if i == 0 else 0.45,
            label="seed 0 (released)" if i == 0 else ("seeds 1, 2 (same recipe)" if i == 1 else None))
for yv, lab in ((17.5, "Stage B, no fine-tuning 17.5%"), (78, "Revo2 scripted teacher 78%")):
    ax.axhline(yv, color=INK2, lw=1, ls="--"); ax.text(10.0, yv + 1.5, lab, color=INK2, fontsize=9, ha="right")
ax.set_xlabel("simulated env steps (millions, 50 Hz)", color=INK); ax.set_ylabel("success, training distribution (%)", color=INK)
ax.set_title("Stage C fine-tuning: reward only, no demonstrations", color=INK, fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.text(0.01, 0.01, "Training rollouts with exploration noise, 10-rollout moving average. 0 real or teleoperation samples.", color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(ROOT / "results" / "plots" / "stageC_ppo_curve.png", dpi=150)
