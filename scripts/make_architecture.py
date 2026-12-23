"""Architecture diagram for the report: report/architecture.png (Stages A, B and C on one page).

Colour = what happens to the component during transfer: grey frozen / retained, white signals, green retargeted
(fixed maps, no learning), amber trained (Stage C only), blue replaced embodiment.
"""
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
INK, INK2 = "#191919", "#555555"
FROZEN, RETARGET, TRAINED, EMBOD, DATA = "#e6e6e6", "#c9eee2", "#fde3a7", "#d3e5fa", "#ffffff"
EDGE = {FROZEN: "#8a8a8a", RETARGET: "#00a07c", TRAINED: "#d68f00", EMBOD: "#257de0", DATA: "#b0b0b0"}


def box(ax, x, y, w, h, title, body="", fc=FROZEN, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=EDGE[fc], lw=1.7 if bold else 1.0))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8.6, color=INK, weight="bold")
    if body:
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=7.1, color=INK2, linespacing=1.4)
    return (x, y, w, h)


def arrow(ax, p, q, label="", dy=0.1, color=INK2, style="-|>", ls="-", va="bottom"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, color=color, lw=1.1, linestyle=ls,
                                 shrinkA=0, shrinkB=1))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, label, ha="center", va=va, fontsize=7.2, color=INK2)


def right(b): return (b[0] + b[2], b[1] + b[3] / 2)
def left(b): return (b[0], b[1] + b[3] / 2)
def top(b): return (b[0] + b[2] / 2, b[1] + b[3])
def bottom(b): return (b[0] + b[2] / 2, b[1])


def main():
    fig, ax = plt.subplots(figsize=(15, 8.6))
    ax.set_xlim(0, 30); ax.set_ylim(0, 17.2); ax.axis("off")
    ax.text(0.2, 16.9, "Dex3-1 → BrainCo Revo2 transfer on a fixed-base Unitree G1_29DoF (MuJoCo, 50 Hz policy / 500 Hz physics)",
            fontsize=12, color=INK, weight="bold", va="top")

    # ---------------- Stage A ----------------
    ax.text(0.2, 15.7, "Stage A: source policy on its own embodiment", fontsize=10, color=INK, weight="bold")
    a_obs = box(ax, 0.3, 12.7, 5.2, 2.5, "Dex3 observation (137-D)", "palm poses, Dex3 hand q (7/hand),\nfingertips, touch, object pose + size,\ntarget, phase", fc=DATA)
    a_pol = box(ax, 7.1, 12.7, 5.4, 2.5, "π_src: Dex3 source policy", "MLP 3×512, LayerNorm + SiLU\nBC + DAgger from a scripted expert\ndex3_source_v3.pt", bold=True)
    a_act = box(ax, 14.1, 12.7, 5.6, 2.5, "Dex3 action (26-D)", "per side: Δpalm position (3),\nΔpalm rotation (3), hand targets (7)", fc=DATA)
    a_rob = box(ax, 23.0, 12.7, 6.5, 2.5, "G1 arms + Dex3-1 hands", "IK → arm PD (500 Hz)\nhand PD, 7 joints per hand\nMuJoCo handover scene", fc=EMBOD)
    arrow(ax, right(a_obs), left(a_pol)); arrow(ax, right(a_pol), left(a_act)); arrow(ax, right(a_act), left(a_rob))
    arrow(ax, (26.25, 12.7), (26.25, 12.2), style="-", ls=(0, (3, 2)))
    arrow(ax, (26.25, 12.2), (2.9, 12.2), style="-", ls=(0, (3, 2)))
    arrow(ax, (2.9, 12.2), (2.9, 12.7), ls=(0, (3, 2)))

    # ---------------- Stages B and C ----------------
    ax.text(0.2, 11.2, "Stages B and C: the same frozen π_src drives the Revo2 hands through retargeting (B); Stage C adds one trained residual",
            fontsize=10, color=INK, weight="bold")
    b_obs = box(ax, 0.3, 7.0, 5.2, 3.5, "Revo2 observation (151-D)", "palm poses, Revo2 hand q (6/hand),\nfingertips, touch (5/hand),\nobject pose + size, target, phase", fc=DATA)
    b_inv = box(ax, 0.3, 2.2, 5.2, 3.8, "Inverse retarget (obs)", "Revo2 hand q → Dex3 hand q\n(contact-aware chain map)\nobject pose re-expressed in\nthe Dex3 grasp frame\n→ Dex3-frame obs (137-D)", fc=RETARGET)
    b_pol = box(ax, 7.1, 2.2, 5.4, 3.8, "π_src (FROZEN)", "same network and weights\nas Stage A\nall 612,378 parameters frozen\nno adapter, no new head", bold=True)
    b_fwd = box(ax, 14.1, 2.2, 5.6, 3.8, "Forward retarget (action)", "palm targets via the grasp frame\n(calibrated from Dex3 rollouts)\nDex3 7 → Revo2 6 finger joints\n(chain map)\n→ base action a_base (24-D)", fc=RETARGET)
    ax.add_patch(plt.Circle((21.35, 4.1), 0.5, fc="white", ec=INK2, lw=1.1))
    ax.text(21.35, 4.1, "+", ha="center", va="center", fontsize=14, color=INK)
    b_rob = box(ax, 23.0, 2.2, 6.5, 3.8, "G1 arms + Revo2 Touch hands", "same G1 body, IK and arm PD\nRevo2 PD, 6 actuators per hand\nofficial Unitree URDF → MJCF", fc=EMBOD)
    res = box(ax, 14.1, 7.0, 8.2, 3.5, "Residual policy r (TRAINED, Stage C only)", "actor MLP 185→256→256→24 (119.6 k params), SiLU\ninput: Dex3-frame obs + a_src + Revo2 hand q and touch\noutput ×0.3 (palm) / ×0.5 (fingers), zero-initialised\none PPO run, 10 M steps (critic used in training only)\ncheckpoints/revo2_gf_ppo_s0", fc=TRAINED, bold=True)

    arrow(ax, bottom(b_obs), top(b_inv))
    arrow(ax, right(b_inv), left(b_pol), "o_src")
    arrow(ax, right(b_pol), left(b_fwd), "a_src")
    arrow(ax, right(b_fwd), (20.85, 4.1), "a_base")
    arrow(ax, (21.85, 4.1), left(b_rob))
    ax.text(21.35, 3.45, "a = clip(a_base + s·r)", ha="center", va="top", fontsize=7.2, color=INK2)
    arrow(ax, (21.35, 7.0), (21.35, 4.6))
    ax.text(21.55, 5.8, "r", ha="left", va="center", fontsize=8, color=INK2)
    # residual inputs
    arrow(ax, (5.5, 9.6), (14.1, 9.6), "Revo2 hand q, touch", color=EDGE[TRAINED])
    arrow(ax, (5.5, 5.0), (6.3, 5.0), color=EDGE[TRAINED], style="-")
    arrow(ax, (6.3, 5.0), (6.3, 8.3), color=EDGE[TRAINED], style="-")
    arrow(ax, (6.3, 8.3), (14.1, 8.3), "o_src", color=EDGE[TRAINED])
    arrow(ax, (13.8, 4.1), (13.8, 7.5), color=EDGE[TRAINED], style="-")
    arrow(ax, (13.8, 7.5), (14.1, 7.5), color=EDGE[TRAINED])
    ax.text(13.6, 7.6, "a_src", ha="right", va="bottom", fontsize=7.2, color=INK2)
    arrow(ax, (26.25, 2.2), (26.25, 1.5), style="-", ls=(0, (3, 2)))
    arrow(ax, (26.25, 1.5), (2.9, 1.5), style="-", ls=(0, (3, 2)))
    arrow(ax, (2.9, 1.5), (2.9, 2.2), ls=(0, (3, 2)))
    ax.text(14.5, 1.1, "closed loop at 50 Hz", ha="center", fontsize=7.6, color=INK2)

    # legend
    lx, ly = 0.3, 0.05
    for i, (fc, name) in enumerate([(FROZEN, "frozen / retained"), (RETARGET, "retargeted (fixed maps)"),
                                    (TRAINED, "trained (Stage C only)"), (EMBOD, "embodiment (hands replaced)"), (DATA, "signal")]):
        x = lx + i * 6.1
        ax.add_patch(FancyBboxPatch((x, ly), 0.6, 0.45, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=EDGE[fc]))
        ax.text(x + 0.85, ly + 0.22, name, va="center", fontsize=8.5, color=INK)
    out = ROOT / "report" / "architecture.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
