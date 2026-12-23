"""System architecture diagram for the report: report/architecture.png.

One figure shows all three stages. The inner loop is the 50 Hz control loop (observation -> retargeting ->
policy -> retargeting -> controllers -> simulator -> next observation); the dashed outer frame is the evaluation
loop that resets the simulator for every test episode and records the metrics. Colour says what happens to each
component during transfer. Sized to be read at the width of an A4 page.
"""
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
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


def main():
    fig, ax = plt.subplots(figsize=(12, 7.3))
    ax.set_xlim(0, 26.5); ax.set_ylim(-1.0, 16.0); ax.axis("off")

    # stage key
    ax.text(0.15, 15.9, "Stage A: Dex3 hands, no retargeting  ·  Stage B: Revo2 hands + retargeting  ·  "
            "Stage C: Stage B + residual  ·  italic tags: stages that use a box", fontsize=9.4, color=INK, va="top")

    # evaluation loop frame
    ax.add_patch(FancyBboxPatch((0.15, 0.2), 26.2, 14.55, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc="none", ec=EDGE[EVAL], lw=1.3, ls=(0, (5, 3))))
    ax.text(0.5, 14.45, "Evaluation loop: for every stage, configuration and seed, reset the scene, run one episode, "
            "log the metrics", fontsize=9.4, color=EDGE[EVAL], weight="bold", va="top")

    # forward path of the 50 Hz control loop
    y, h = 7.3, 3.3
    my = y + h / 2
    box(ax, 0.5, y, 3.9, h, "Observation", "palm poses,\nhand joints, touch,\nobject pose, phase", SIGNAL)
    box(ax, 5.35, y, 4.3, h, "Retarget obs", "Revo2 → Dex3 view:\nhand posture, palm\nin the grasp frame", RETARGET, tag="B, C")
    box(ax, 10.6, y, 3.9, h, "Dex3 policy", "π_src, handover MLP\n612 k parameters\nfrozen", FROZEN, lw=2.0, tag="A, B, C")
    box(ax, 15.45, y, 4.3, h, "Retarget action", "Dex3 → Revo2:\npalm via grasp frame,\n7 → 6 finger targets", RETARGET, tag="B, C")
    ax.add_patch(plt.Circle((20.65, my), 0.42, fc="white", ec=INK2, lw=1.3))
    ax.text(20.65, my, "+", ha="center", va="center", fontsize=15, color=INK)
    box(ax, 21.55, y, 4.45, h, "Controllers", "arm IK → joint PD\nhand joint PD\n500 Hz, not learned", FROZEN, tag="A, B, C")
    path(ax, [(4.4, my), (5.35, my)], label="o", lpos=(4.88, my + 0.12))
    path(ax, [(9.65, my), (10.6, my)], label="o_src", lpos=(10.13, my + 0.2))
    path(ax, [(14.5, my), (15.45, my)], label="a_src", lpos=(14.98, my - 0.15), lva="top")
    path(ax, [(19.75, my), (20.23, my)])
    path(ax, [(21.07, my), (21.55, my)])
    ax.text(20.65, my - 0.6, "targets", ha="center", va="top", fontsize=7.8, color=INK2)

    # residual (Stage C) and its training
    box(ax, 10.6, 10.95, 9.15, 2.85, "Residual policy (Stage C only)",
        "the only trained module\nMLP 185→256→256→24, 120 k parameters\nbounded output, zero-initialised", TRAINED, lw=2.0)
    path(ax, [(7.5, y + h), (7.5, 11.5), (10.6, 11.5)], color=EDGE[TRAINED], label="o_src, hand\njoints, touch",
         lpos=(7.3, 11.2), lha="right", lva="center")
    path(ax, [(14.98, my), (14.98, 10.95)], color=EDGE[TRAINED])
    path(ax, [(19.75, 11.5), (20.65, 11.5), (20.65, my + 0.42)], color=EDGE[TRAINED])
    box(ax, 21.55, 10.95, 4.45, 2.85, "PPO training", "Stage C only\nsimulation, 10 M steps", SIGNAL)
    path(ax, [(21.55, 12.9), (19.75, 12.9)], color=EDGE[TRAINED], ls=(0, (3, 2)))
    ax.text(20.65, 13.0, "updates", ha="center", va="bottom", fontsize=7.8, color=EDGE[TRAINED])

    # simulator and the return path
    box(ax, 5.35, 3.55, 14.4, 2.3, "MuJoCo: Unitree G1_29DoF, fixed base, 500 Hz physics",
        "Dex3-1 hands (Stage A) or BrainCo Revo2 Touch hands (Stages B, C)\n"
        "object, pose and physics set by the test configuration", SIM, lw=1.5)
    path(ax, [(23.8, y), (23.8, 4.7), (19.75, 4.7)], label="torques", lpos=(23.95, 5.9), lha="left")
    path(ax, [(5.35, 4.7), (2.45, 4.7), (2.45, y)], label="next\nobservation", lpos=(2.25, 5.95), lha="right",
         lva="center")
    ax.text(12.55, 6.45, "control loop: one action every 20 ms (50 Hz)", ha="center", fontsize=8.6, color=INK2,
            style="italic")

    # evaluation harness
    box(ax, 0.5, 0.55, 6.5, 2.3, "Test configurations", "C1–C12, 3 seeds × 50 trials,\nthe same for every stage", EVAL)
    box(ax, 19.0, 0.55, 7.0, 2.3, "Metrics M1–M6", "success, drops, contacts, force,\nerror, time → tables, plots", EVAL)
    path(ax, [(7.0, 1.7), (8.5, 1.7), (8.5, 3.55)], color=EDGE[EVAL], label="reset", lpos=(8.7, 2.5), lha="left")
    path(ax, [(17.5, 3.55), (17.5, 1.7), (19.0, 1.7)], color=EDGE[EVAL], label="episode log", lpos=(17.3, 2.5),
         lha="right")

    # legend
    items = [(FROZEN, "frozen / retained"), (RETARGET, "retargeting (fixed maps)"), (TRAINED, "trained"),
             (SIM, "simulator (hands swapped)"), (EVAL, "evaluation"), (SIGNAL, "signal / training only")]
    x = 0.2
    for fc, name in items:
        ax.add_patch(FancyBboxPatch((x, -0.8), 0.55, 0.42, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=EDGE[fc]))
        ax.text(x + 0.8, -0.59, name, va="center", fontsize=8.8, color=INK)
        x += 1.6 + 0.18 * len(name)

    out = ROOT / "report" / "architecture.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
