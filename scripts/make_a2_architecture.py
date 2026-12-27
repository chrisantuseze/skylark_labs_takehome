"""Assignment 2 system architecture: docs/assignment2_architecture.png.

Top band: data and training pipeline. Middle: the deployed control stack (GR00T N1.7 VLA -> GEAR-SONIC body
controller, plus a tactile hand controller for the Revo2 hands) with the safety supervisor in front of the robot.
Bottom: the plant, either Isaac Lab / MuJoCo in simulation or the real G1 with Revo2 Touch hands. Colour says
what happens to each component during adaptation (same key as the Assignment 1 diagram).
"""
import pathlib
import sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
# Drawing helpers, copied from the Assignment 1 diagram script so the two figures stay independent.
INK, INK2 = "#191919", "#4a4a4a"
FROZEN, RETARGET, TRAINED, SIM, SIGNAL, EVAL = "#e6e6e6", "#c9eee2", "#fde3a7", "#d3e5fa", "#ffffff", "#f3eefc"
EDGE = {FROZEN: "#7a7a7a", RETARGET: "#00a07c", TRAINED: "#d68f00", SIM: "#257de0", SIGNAL: "#9a9a9a",
        EVAL: "#7a5bc4"}
TITLE, BODY, LABEL = 9.8, 8.4, 8.2


def box(ax, x, y, w, h, title, body="", fc=FROZEN, lw=1.1, tag=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=EDGE[fc], lw=lw))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=TITLE, color=INK, weight="bold")
    if body:
        ax.text(x + w / 2, y + h - 0.85, body, ha="center", va="top", fontsize=BODY, color=INK2, linespacing=1.3)
    if tag:
        ax.text(x + w - 0.15, y + 0.12, tag, ha="right", va="bottom", fontsize=7.8, color=EDGE[fc], style="italic")


def path(ax, pts, color=INK2, ls="-", label=None, lpos=None, lha="center", lva="bottom"):
    for p, q in zip(pts[:-2], pts[1:-1]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=1.3, ls=ls, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=12,
                                 color=color, lw=1.3, linestyle=ls, shrinkA=0, shrinkB=1))
    if label:
        ax.text(*lpos, label, ha=lha, va=lva, fontsize=LABEL, color=color)


ROOT = pathlib.Path(__file__).resolve().parents[1]
NEW = RETARGET          # green: new for the Revo2 hands, written by hand


def main():
    fig, ax = plt.subplots(figsize=(12, 7.7))
    ax.set_xlim(0, 26.5); ax.set_ylim(-0.9, 17.0); ax.axis("off")

    # ---------------- data and training pipeline (top band)
    # sim teleop seeds are multiplied by the synthetic-data step; real demos go straight into the mix
    ax.add_patch(FancyBboxPatch((0.15, 11.0), 26.2, 5.85, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc="none", ec=EDGE[EVAL], lw=1.3, ls=(0, (5, 3))))
    ax.text(0.5, 16.65, "Data and training (offline)", fontsize=9.6, color=EDGE[EVAL], weight="bold", va="top")
    yu, hu = 13.55, 2.55            # upper row: sim seeds -> synthetic data
    yl, hl = 11.35, 1.95            # lower row: real teleop
    yb, hb = 11.35, 4.75            # full-height boxes
    box(ax, 0.5, yu, 4.6, hu, "Sim teleop", "PICO VR + SONIC\n20 demos (seeds)", SIGNAL)
    box(ax, 0.5, yl, 4.6, hl, "Real teleop", "50 demos + 20 recovery", SIGNAL)
    box(ax, 6.0, yu, 5.0, hu, "Synthetic data", "Mimic: seeds → ~5 k\nRL teacher rollouts\nCosmos visual augment.", SIM)
    box(ax, 11.9, yb, 4.6, hb, "Co-training mix", "sim : real ≈ 4 : 1\nsuccess + force filter\nheld-out real val set", SIGNAL)
    box(ax, 17.4, yb, 4.2, hb, "Fine-tuning", "GR00T finetune\n~20 k steps\nthen sim DAgger", TRAINED)
    box(ax, 22.5, yb, 3.5, hb, "Evaluation", "sim configs\nC1–C6, M1–M6\nreal gates S0–S5", SIGNAL)
    ym, yr = yu + hu / 2, yl + hl / 2
    path(ax, [(5.1, ym), (6.0, ym)])
    path(ax, [(11.0, ym), (11.9, ym)])
    path(ax, [(5.1, yr), (11.9, yr)], label="real demos, used directly", lpos=(8.5, yr + 0.12))
    for x0, x1 in ((16.5, 17.4), (21.6, 22.5)):
        path(ax, [(x0, yb + hb / 2), (x1, yb + hb / 2)])

    # ---------------- control stack (middle)
    y, h = 4.6, 5.0
    box(ax, 0.5, y, 4.6, h, "Observations", "head RGB-D camera\ntask prompt\nbody q (29), hand q (2×6)\nfingertip touch (2×5)", SIGNAL)
    ax.add_patch(FancyBboxPatch((6.0, y), 9.9, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="white", ec=INK2, lw=1.6))
    ax.text(6.35, y + h - 0.25, "GR00T N1.7-3B", ha="left", va="top",
            fontsize=9.8, weight="bold", color=INK)
    box(ax, 6.3, y + 0.3, 2.95, 3.7, "VLM", "Cosmos-Reason2\n2B\nfrozen", FROZEN)
    box(ax, 9.5, y + 0.3, 2.95, 3.7, "Encoders", "G1 + SONIC,\nreused; hands\nremapped,\nfine-tuned", TRAINED)
    box(ax, 12.7, y + 0.3, 2.9, 3.7, "DiT head", "flow matching\n40-step chunks\nfine-tuned", TRAINED, lw=2.0)
    path(ax, [(5.1, y + h / 2), (6.0, y + h / 2)])
    xo, wo, xs = 17.9, 3.7, 22.9
    box(ax, xo, y + 2.75, wo, 2.25, "GEAR-SONIC", "body controller\nfrozen, 50 Hz", FROZEN, lw=2.0)
    box(ax, xo, y, wo, 2.3, "Hand controller", "Revo2 targets +\ntactile grip / slip", NEW)
    path(ax, [(15.9, y + 3.9), (xo, y + 3.9)], label="64-D token", lpos=(16.9, y + 4.0))
    path(ax, [(15.9, y + 1.15), (xo, y + 1.15)], label="2×6 joints", lpos=(16.9, y + 1.25))
    box(ax, xs, y, 3.1, h, "Safety", "force, joint and\nvelocity limits\nworkspace box\nfall, e-stop", FROZEN)
    path(ax, [(xo + wo, y + 3.9), (xs, y + 3.9)], label="29 q*", lpos=(22.25, y + 4.0))
    path(ax, [(xo + wo, y + 1.15), (xs, y + 1.15)], label="12 q*", lpos=(22.25, y + 1.25))

    # ---------------- plant (bottom): simulation or the real robot behind the same interface
    yp, hp = 0.0, 3.0
    ax.add_patch(FancyBboxPatch((6.0, yp), 20.0, hp, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="none", ec=EDGE[SIM], lw=1.0, ls=(0, (2, 2))))
    box(ax, 6.3, yp + 0.25, 9.0, hp - 0.5, "Simulation", "Isaac Lab (training, synthetic data)\nMuJoCo (sim-to-sim check)", SIM)
    ax.text(15.9, yp + hp / 2, "or", ha="center", va="center", fontsize=9.6, color=INK, weight="bold")
    box(ax, 16.5, yp + 0.25, 9.2, hp - 0.5, "Real robot", "G1_29DoF + Revo2 Touch, joint PD\nJetson onboard, VLA on GPU server", SIM)
    path(ax, [(24.45, y), (24.45, yp + hp)], label="joint commands", lpos=(24.3, y - 0.8), lha="right", lva="center")
    path(ax, [(6.0, yp + hp / 2), (2.8, yp + hp / 2), (2.8, y)], label="next observation", lpos=(3.0, yp + hp / 2 + 0.15),
         lha="left")

    # training updates the trainable parts
    path(ax, [(19.5, yb), (19.5, 10.4), (11.0, 10.4), (11.0, y + 4.0)], color=EDGE[TRAINED], ls=(0, (3, 2)))
    path(ax, [(14.15, 10.4), (14.15, y + 4.0)], color=EDGE[TRAINED], ls=(0, (3, 2)))
    ax.text(15.3, 10.5, "trains these two only (VLM stays frozen)", ha="center", va="bottom", fontsize=7.8,
            color=EDGE[TRAINED])

    handles = [Patch(fc=FROZEN, ec=EDGE[FROZEN], label="pretrained, frozen / not learned"),
               Patch(fc=NEW, ec=EDGE[NEW], label="new for Revo2 (hand-written)"),
               Patch(fc=TRAINED, ec=EDGE[TRAINED], label="pretrained, fine-tuned"),
               Patch(fc=SIM, ec=EDGE[SIM], label="simulation / hardware"),
               Patch(fc=SIGNAL, ec=EDGE[SIGNAL], label="data, signals")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=5, fontsize=8.2, frameon=False)
    out = ROOT / "docs" / "assignment2_architecture.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
