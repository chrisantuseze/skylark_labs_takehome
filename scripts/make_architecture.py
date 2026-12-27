"""System architecture diagram for the report: report/architecture.png.

Three rows, one per stage, each built from the one above it:
  A  the Dex3 source policy drives the Dex3 robot directly;
  B  the same frozen policy drives the Revo2 robot through two fixed translators
     (Revo2 observation -> Dex3 observation, Dex3 action -> Revo2 command);
  C  Stage B with the policy's last two transformer blocks and output layers fine-tuned with DPPO;
     the translators and the rest of the policy stay as they are.
Every row is a closed 50 Hz loop: the robot's next observation goes back to the start of the row.
"""
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
INK, INK2 = "#191919", "#4a4a4a"
FROZEN, TRANSLATE, TRAINED, ROBOT, SIGNAL = "#e6e6e6", "#c9eee2", "#fde3a7", "#d3e5fa", "#ffffff"
EDGE = {FROZEN: "#7a7a7a", TRANSLATE: "#00a07c", TRAINED: "#d68f00", ROBOT: "#257de0", SIGNAL: "#9a9a9a"}
TITLE, BODY = 10.5, 9.0


def box(ax, x, y, w, h, title, body="", fc=FROZEN, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=EDGE[fc], lw=lw))
    two = "\n" in body
    ty = y + h / 2 + (0.45 if two else 0.28 if body else 0)
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=TITLE, color=INK, weight="bold")
    if body:
        ax.text(x + w / 2, y + h / 2 - (0.22 if two else 0.3), body, ha="center", va="center",
                fontsize=BODY - (0.6 if two else 0), color=INK2, linespacing=1.15)


def arrow(ax, p, q, color=INK2, label=None, lpos=None, ha="center", va="bottom"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, ha=ha, va=va, fontsize=8.6, color=color)


def path(ax, pts, color=INK2):
    for p, q in zip(pts[:-2], pts[1:-1]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=1.4, solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color)


def loop_back(ax, x0, x1, y_mid, h):
    """Return path under a row: from the robot box back to the first box."""
    yb = y_mid - h / 2 - 0.35
    ax.plot([x1, x1, x0], [y_mid - h / 2, yb, yb], color=INK2, lw=1.1, ls=(0, (3, 2)))
    ax.add_patch(FancyArrowPatch((x0, yb), (x0, y_mid - h / 2), arrowstyle="-|>", mutation_scale=11,
                                 color=INK2, lw=1.1, ls=(0, (3, 2)), shrinkA=0, shrinkB=0))
    ax.text((x0 + x1) / 2, yb - 0.08, "next observation, every 20 ms", ha="center", va="top", fontsize=8.2,
            color=INK2, style="italic")


def row_label(ax, y, letter, text):
    ax.text(0.1, y + 0.25, letter, ha="left", va="center", fontsize=15, weight="bold", color=INK)
    ax.text(0.1, y - 0.35, text, ha="left", va="center", fontsize=8.6, color=INK2, linespacing=1.25)


def main():
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 25); ax.set_ylim(0.3, 13.4); ax.axis("off")
    h = 1.6
    X0 = 3.2                      # first box
    ROBOT_X, ROBOT_W = 20.6, 4.2  # robot box, right end of every row

    # ---- Stage A
    yA = 12.3
    row_label(ax, yA, "A", "source,\nas trained")
    box(ax, X0, yA - h / 2, 3.2, h, "Dex3 obs", "137 numbers", SIGNAL)
    box(ax, 9.6, yA - h / 2, 4.0, h, "Dex3 policy", "flow DiT, 5.2 M", FROZEN, lw=2.2)
    box(ax, ROBOT_X, yA - h / 2, ROBOT_W, h, "G1 + Dex3 hands", "arm IK + joint PD\nMuJoCo, 500 Hz", ROBOT)
    arrow(ax, (X0 + 3.2, yA), (9.6, yA))
    arrow(ax, (13.6, yA), (ROBOT_X, yA), label="Dex3 actions (26), 8-step chunks", lpos=(17.1, yA + 0.1))
    loop_back(ax, X0 + 1.6, ROBOT_X + ROBOT_W / 2, yA, h)

    # ---- Stage B
    yB = 8.5
    row_label(ax, yB, "B", "same policy,\nnew hands")
    box(ax, X0, yB - h / 2, 3.2, h, "Revo2 obs", "", SIGNAL)
    box(ax, 7.2, yB - h / 2, 1.9, h, "T_obs", "", TRANSLATE)
    box(ax, 9.6, yB - h / 2, 4.0, h, "Dex3 policy", "unchanged", FROZEN, lw=2.2)
    box(ax, 14.1, yB - h / 2, 1.9, h, "T_act", "", TRANSLATE)
    box(ax, ROBOT_X, yB - h / 2, ROBOT_W, h, "G1 + Revo2 hands", "arm IK + joint PD\nMuJoCo, 500 Hz", ROBOT)
    arrow(ax, (X0 + 3.2, yB), (7.2, yB))
    arrow(ax, (9.1, yB), (9.6, yB))
    arrow(ax, (13.6, yB), (14.1, yB))
    arrow(ax, (16.0, yB), (ROBOT_X, yB), label="Revo2 command", lpos=(18.3, yB + 0.1))
    ax.text(8.15, yB + h / 2 + 0.12, "Revo2 → Dex3", ha="center", va="bottom", fontsize=8.6, color=EDGE[TRANSLATE])
    ax.text(15.05, yB + h / 2 + 0.12, "Dex3 → Revo2", ha="center", va="bottom", fontsize=8.6, color=EDGE[TRANSLATE])
    loop_back(ax, X0 + 1.6, ROBOT_X + ROBOT_W / 2, yB, h)

    # ---- Stage C: same loop as B; the policy's last blocks and output layers are fine-tuned
    yC = 4.6
    row_label(ax, yC, "C", "B + fine-tuned\nlast layers")
    box(ax, X0, yC - h / 2, 3.2, h, "Revo2 obs", "", SIGNAL)
    box(ax, 7.2, yC - h / 2, 1.9, h, "T_obs", "", TRANSLATE)
    box(ax, 9.45, yC - h / 2, 2.15, h, "frozen", "encoder,\nblocks 0-1", FROZEN, lw=2.2)
    box(ax, 11.75, yC - h / 2, 2.0, h, "tuned", "blocks 2-3,\noutput", TRAINED, lw=2.2)
    box(ax, 14.1, yC - h / 2, 1.9, h, "T_act", "", TRANSLATE)
    box(ax, ROBOT_X, yC - h / 2, ROBOT_W, h, "G1 + Revo2 hands", "arm IK + joint PD\nMuJoCo, 500 Hz", ROBOT)
    arrow(ax, (X0 + 3.2, yC), (7.2, yC))
    arrow(ax, (9.1, yC), (9.45, yC))
    arrow(ax, (13.75, yC), (14.1, yC))
    arrow(ax, (16.0, yC), (ROBOT_X, yC), label="Revo2 command", lpos=(18.3, yC + 0.1))
    yb = yC + h / 2 + 0.42  # bracket over both policy boxes, label above it
    ax.plot([9.45, 9.45, 13.75, 13.75], [yb - 0.12, yb, yb, yb - 0.12], color=EDGE[TRAINED], lw=1.1)
    ax.text(11.6, yb + 0.06, "same Dex3 policy, last layers fine-tuned", ha="center", va="bottom", fontsize=8.6, color=EDGE[TRAINED])
    ax.text(8.15, yC + h / 2 + 0.12, "Revo2 → Dex3", ha="center", va="bottom", fontsize=8.6, color=EDGE[TRANSLATE])
    ax.text(15.05, yC + h / 2 + 0.12, "Dex3 → Revo2", ha="center", va="bottom", fontsize=8.6, color=EDGE[TRANSLATE])
    loop_back(ax, X0 + 1.6, ROBOT_X + ROBOT_W / 2, yC, h)
    ax.text(11.6, 1.9, "Stage C trains 2.5 M of the 5.2 M policy parameters with DPPO in simulation (10 M steps).\n"
            "The translators, the observation encoder and blocks 0-1 are bit-identical to Stages A and B.\n"
            "Evaluation loop: each row runs 150 episodes on every test configuration (C1-C12), scored for M1-M6.",
            ha="center", va="center", fontsize=9.0, color=INK2, linespacing=1.4)

    # legend
    items = [(FROZEN, "frozen: never changes"), (TRANSLATE, "fixed translator (no learning)"),
             (TRAINED, "fine-tuned in Stage C"), (ROBOT, "simulated robot and controllers")]
    x = 3.2
    for fc, name in items:
        ax.add_patch(FancyBboxPatch((x, 0.45), 0.55, 0.42, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=EDGE[fc]))
        ax.text(x + 0.8, 0.66, name, va="center", fontsize=9.2, color=INK)
        x += 1.8 + 0.17 * len(name)

    out = ROOT / "report" / "architecture.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
