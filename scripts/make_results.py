"""The consolidated results table for the DiT design (all common metrics M1-M6 and the assignment-specific
metrics) and the evaluation plots, from the saved evaluation runs in results/eval/. Rows whose evaluation files
do not exist yet are skipped. The MLP-source results are in scripts/make_results_mlp.py (appendix).

Writes results/RESULTS.md, results/plots/success_by_stage.png, results/plots/failure_modes.png and
results/plots/tracking_error.png.
"""
import json, math, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from failure_analysis import classify, MODES  # noqa: E402

E = ROOT / "results" / "eval"
STAGES = [  # (label, files)
    ("A: Dex3 DiT source", ["dit_stageA_eval_matrix.json"]),
    ("B before: Revo2, MLP translator", ["dit_stageB_eval_matrix.json"]),
    ("B: Revo2, DiT translator", ["dit_stageB_tdit_eval_matrix.json"]),
    ("C: B + DPPO fine-tuning (2 training seeds pooled)", ["dit_dppo_tdit_eval_matrix.json", "dit_dppo_tdit_s1_eval_matrix.json"]),
]
REFS = [("C, released checkpoint: seed 0", ["dit_dppo_tdit_eval_matrix.json"]),
        ("C, seed 1", ["dit_dppo_tdit_s1_eval_matrix.json"]),
        ("Ablation: C with the MLP translator", ["dit_dppo_eval_matrix.json"]),
        ("Ablation: B without a translator (name-matched joints)", ["dit_stageB_naive_eval_matrix.json"]),
        ("Ablation: C without a translator", ["dit_dppo_naive_eval_matrix.json"]),
        ("Appendix: MLP source, Stage A", ["stageA.json"]),
        ("Appendix: MLP source, Stage B (MLP translator)", ["stageB_grasp_frame.json"]),
        ("Appendix: MLP source, Stage C (PPO on last 2 layers)", ["mlp_srcft_eval_matrix.json"]),
        ("Appendix: MLP source, Stage C (PPO residual, seed 0; shelved)", ["stageC_ppo_s0.json"]),
        ("Revo2 scripted teacher (reference, not a policy stage)", ["expert_revo2.json"])]
CFGS = ["C1_nominal", "C2_pose_shift", "C3_physics_shift", "C4_heldout_object", "C5_heldout_pose"]
SHORT = ["C1 nominal", "C2 pose shift", "C3 physics shift", "C4 held-out object", "C5 held-out pose"]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def have(files):
    return all((E / f).exists() for f in files)


def load(files):
    files = [f for f in files if (E / f).exists()]
    eps = {c: [] for c in CFGS}
    for f in files:
        d = json.loads((E / f).read_text())["configs"]
        for c in CFGS:
            eps[c] += d[c]["episodes"]
    return eps


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def row(label, eps):
    allep = [e for c in CFGS for e in eps[c]]
    n = len(allep)
    r = dict(label=label, n=n)
    for c in CFGS:
        k = sum(e["success"] for e in eps[c]); lo, hi = wilson(k, len(eps[c]))
        r[c] = (100 * k / len(eps[c]), 100 * lo, 100 * hi)
    f = lambda key: 100 * mean([float(bool(e.get(key))) for e in allep])
    r.update(success=f("success"), grasp=f("grasp_success"), handover=f("handover_success"), drop=f("drop"),
             hand_hand=f("hand_hand_contact"), hand_table=f("hand_table_contact"),
             excess=100 * mean([float(e.get("excess_force_steps", 0) > 0) for e in allep]),
             peak_force=float(np.median([e["max_contact_force"] for e in allep if e.get("max_contact_force") is not None] or [np.nan])),
             jl=100 * mean([float(e.get("joint_limit_steps", 0) > 0) for e in allep]),
             tip=mean([e.get("tip_err_mm") for e in allep]), wrist=mean([e.get("wrist_err_mm") for e in allep]),
             t=float(np.median([e["t_success"] for e in allep if e["success"] and e.get("t_success")] or [np.nan])))
    fails = [classify(e) for e in allep if not e["success"]]
    counts = {m: fails.count(m) for m in MODES}
    r["fail_counts"] = counts
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:2]
    r["dominant"] = ", ".join(f"{m} {MODES[m]} ({v})" for m, v in top if v) or "none"
    r["tips"] = [e.get("tip_err_mm") for e in allep if e.get("tip_err_mm") is not None]
    r["wrists"] = [e.get("wrist_err_mm") for e in allep if e.get("wrist_err_mm") is not None]
    return r


X = ROOT / "results"
XCFGS = ["C6_heldout_ellipsoid", "C7_heldout_thin_rod", "C8_heldout_tall_plank", "C9_heldout_pose_near",
         "C10_heldout_pose_far", "C11_heldout_pose_outer", "C12_heldout_pose_inner"]
XSHORT = ["C6 ellipsoid", "C7 thin rod", "C8 tall plank", "C9 near", "C10 far", "C11 outer", "C12 inner"]
XROWS = [("A: Dex3 DiT source", "eval/dit_stageA_heldout_extended"), ("B: Revo2, DiT translator", "eval/dit_stageB_tdit_heldout_extended"),
         ("**C: DPPO fine-tuning, 2 seeds pooled**", ["eval/dit_dppo_tdit_heldout_extended", "eval/dit_dppo_tdit_s1_heldout_extended"]),
         ("C, released checkpoint: seed 0", "eval/dit_dppo_tdit_heldout_extended"), ("C, seed 1", "eval/dit_dppo_tdit_s1_heldout_extended"),
         ("Ablation: C with the MLP translator", "eval/dit_dppo_heldout_extended"),
         ("Ablation: C without a translator", "eval/dit_dppo_naive_heldout_extended"),
         ("Appendix: MLP source, Stage A", "heldout_ext/stageA"),
         ("Appendix: MLP source, Stage C (PPO on last 2 layers)", "eval/mlp_srcft_heldout_extended"),
         ("Revo2 scripted teacher (reference)", "heldout_ext/expert_revo2")]


def xload(f):
    fs = f if isinstance(f, list) else [f]
    fs = [g for g in fs if (X / f"{g}.json").exists()]
    if not fs:
        return None
    ds = [json.loads((X / f"{g}.json").read_text())["configs"] for g in fs]
    out = {}
    for c in XCFGS:
        e = [x for d in ds for x in d[c]["episodes"]]; k = sum(x["success"] for x in e); lo, hi = wilson(k, len(e))
        out[c] = (100 * k / len(e), 100 * lo, 100 * hi)
    return out


def extended_section():
    md = ["", "## M1 on the extended held-out set (`configs/heldout_extended.yaml`, DEVIATIONS L24)", "",
          "Seven more test configurations, defined by fixed rules before any policy was scored on them: three new objects outside "
          "the training family (C6–C8) and the object 3 cm beyond each face of the training box (C9–C12). 150 episodes per cell per training seed.", "",
          "| Stage | " + " | ".join(XSHORT) + " | mean |", "|---|" + "---|" * (len(XCFGS) + 1)]
    data = {}
    for label, f in XROWS:
        r = xload(f)
        if r is None:
            continue
        data[f if isinstance(f, str) else "stageC_pooled"] = (label, r)
        md.append(f"| {label} | " + " | ".join(f"{r[c][0]:.1f} [{r[c][1]:.0f}–{r[c][2]:.0f}]" for c in XCFGS)
                  + f" | {np.mean([r[c][0] for c in XCFGS]):.1f} |")
    P = ROOT / "results" / "plots"
    fig, ax = plt.subplots(figsize=(10, 4)); style(ax)
    show = [("eval/dit_stageA_heldout_extended", "A: Dex3 DiT source"), ("eval/dit_stageB_tdit_heldout_extended", "B: Revo2, DiT translator"),
            ("stageC_pooled", "C: DPPO fine-tuning (training seeds pooled)"), ("heldout_ext/expert_revo2", "Revo2 scripted teacher (reference)")]
    w = 0.2; x = np.arange(len(XCFGS))
    for i, (f, name) in enumerate(show):
        r = data[f][1]
        v = np.array([r[c][0] for c in XCFGS]); lo = v - np.array([r[c][1] for c in XCFGS]); hi = np.array([r[c][2] for c in XCFGS]) - v
        ax.bar(x + (i - 1.5) * w, v, w * 0.9, color={"eval/dit_stageA_heldout_extended": COL[0], "eval/dit_stageB_tdit_heldout_extended": COL[2], "stageC_pooled": COL[3]}.get(f, "#9a9a9a"), label=name, yerr=[lo, hi],
               ecolor=INK2, capsize=2, error_kw=dict(lw=0.8))
        for xi, vi in zip(x + (i - 1.5) * w, v):
            if vi < 0.5:
                ax.text(xi, 3.5, "0", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(x, XSHORT, color=INK, fontsize=9); ax.set_ylim(0, 105); ax.set_ylabel("task success (%)", color=INK)
    ax.set_title("M1 on the extended held-out set: 3 new objects, 4 new poses (95% Wilson intervals)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout(); fig.savefig(P / "heldout_extended.png", dpi=150); plt.close(fig)
    return md


def tstr(v):
    return "—" if math.isnan(v) else f"{v:.1f}"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(INK2); ax.spines["bottom"].set_color(INK2); ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def main():
    rows = [row(l, load(f)) for l, f in STAGES]
    refs = [row(l, load(f)) for l, f in REFS if have(f)]
    lat = json.loads((ROOT / "results" / "latency_M4_dit.json").read_text())
    n_c = len([f for f in STAGES[-1][1] if (E / f).exists()])
    md = ["# Results: all required metrics (DiT design)", "",
          "Generated by `scripts/make_results.py` from `results/eval/*.json`. 50 trials × 3 evaluation seeds per configuration "
          "(150 episodes per cell per training seed). Evaluation seeds are fixed and shared across stages. Brackets are 95% Wilson intervals. "
          f"The Stage C row pools {n_c} independent training seed(s) of the same DPPO recipe to show the method's result and its spread; "
          "the released checkpoint is seed 0 (`checkpoints/revo2_dit_dppo_tdit/policy.pt`), the first run, chosen before the other seeds existed. "
          "Ablations and the MLP-source rows (appendix) follow the method rows.", "",
          "## M1: task success by configuration (%)", "",
          "| Stage | " + " | ".join(SHORT) + " | mean |", "|---|" + "---|" * 6]
    for r in rows + refs:
        md.append(f"| {r['label']} | " + " | ".join(f"{r[c][0]:.1f} [{r[c][1]:.0f}–{r[c][2]:.0f}]" for c in CFGS) + f" | {r['success']:.1f} |")
    md += extended_section()
    md += ["", "## Assignment-specific and common metrics (pooled over C1–C5)", "",
           "| Stage | grasp % | handover % | task % | drops % | hand–hand contact % | hand–table contact % | episodes with excess force % | median peak contact force (N) | joint-limit episodes % | fingertip err (mm) | wrist err (mm) | median completion (s) |",
           "|---|" + "---|" * 12]
    for r in rows + refs:
        md.append(f"| {r['label']} | {r['grasp']:.1f} | {r['handover']:.1f} | {r['success']:.1f} | {r['drop']:.1f} | {r['hand_hand']:.1f} | "
                  f"{r['hand_table']:.1f} | {r['excess']:.1f} | {r['peak_force']:.1f} | {r['jl']:.1f} | {r['tip']:.1f} | {r['wrist']:.1f} | {tstr(r['t'])} |")
    md += ["",
           "- **M2 tracking error** is measured against the commanded targets of each stage (Stage A: the Dex3 policy's own commands; "
           "Stages B/C: the retargeted fingertip and wrist targets).",
           "- **M3 balance:** the base is fixed (allowed by the assignment), so falls do not apply; undesired contacts, drops, force and joint limits are reported above.",
           "", "## M4: timing", "",
           "| Policy | per-step median (ms) | p99 (ms) | worst step: one network call (ms) | control period (ms) |", "|---|---|---|---|---|"]
    for k, v in lat.items():
        md.append(f"| {k} | {v['policy_ms_median']:.2f} | {v['policy_ms_p99']:.2f} | {v['policy_ms_max']:.1f} | {v['control_period_ms']:.0f} (50 Hz) |")
    md += ["", "One CPU thread on a shared, loaded machine, 5 flow steps. The DiT runs its network once per 8-step chunk, so most steps "
           "only pop a queued action and the worst step is one network call. On a GPU one call takes 14 ms (p95 19 ms). "
           "On hardware the next chunk is computed while the current one executes (8 × 20 ms = 160 ms).", "",
           "## M5: adaptation cost", "", "Per training seed: 10 M simulated control steps (about 35 k episodes), about 3.3 h on one GPU with 16 "
           "parallel simulations; 0 real or teleoperation samples. Learning curves: `results/plots/stageC_dppo_curve.png`.", "",
           "## M6: failure analysis (counts over all failed episodes, C1–C5)", "",
           "| Stage | failures | " + " | ".join(MODES) + " | dominant |", "|---|---|" + "---|" * (len(MODES) + 1)]
    for r in rows + refs:
        fc = r["fail_counts"]
        md.append(f"| {r['label']} | {sum(fc.values())} | " + " | ".join(str(fc[m] or "") for m in MODES) + f" | {r['dominant']} |")
    md += ["", "Mode definitions: " + "; ".join(f"{k} {v}" for k, v in MODES.items()) + " (`scripts/failure_analysis.py`). "
           "Mechanistic explanation of the Stage B failures: `results/failures/stageB_failure_analysis.md`.", "",
           "## Plots", "", "- `results/plots/success_by_stage.png`: M1 by stage and configuration with 95% intervals",
           "- `results/plots/failure_modes.png`: M6 failure modes per stage",
           "- `results/plots/tracking_error.png`: M2 fingertip and wrist error distributions",
           "- `results/plots/heldout_extended.png`: M1 on the extended held-out set (3 more objects, 4 more poses)",
           "- `results/plots/stageC_dppo_curve.png`: M5 learning curves", "- `results/analysis/fingertip_workspace.png`: Dex3 vs Revo2 fingertip workspace"]
    (ROOT / "results" / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    P = ROOT / "results" / "plots"
    # M1 grouped bars
    fig, ax = plt.subplots(figsize=(9, 4)); style(ax)
    w = 0.2; x = np.arange(len(CFGS))
    for i, r in enumerate(rows):
        v = np.array([r[c][0] for c in CFGS]); lo = v - np.array([r[c][1] for c in CFGS]); hi = np.array([r[c][2] for c in CFGS]) - v
        ax.bar(x + (i - 1.5) * w, v, w * 0.9, color=COL[i], label=r["label"], yerr=[lo, hi], ecolor=INK2, capsize=2, error_kw=dict(lw=0.8))
        for xi, vi in zip(x + (i - 1.5) * w, v):
            if vi < 0.5:
                ax.text(xi, 3.5, "0", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(x, SHORT, color=INK); ax.set_ylim(0, 105); ax.set_ylabel("task success (%)", color=INK)
    ax.set_title("M1: success by stage and configuration (95% Wilson intervals)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout(); fig.savefig(P / "success_by_stage.png", dpi=150); plt.close(fig)
    # M6 stacked failure modes (top modes + other)
    keep = ["F1", "F3", "F7", "F8"]
    fig, ax = plt.subplots(figsize=(9, 3.6)); style(ax); ax.grid(False); ax.grid(axis="x", color=GRID, lw=0.8)
    labels = [r["label"] for r in rows]; y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    series = [(m, MODES[m], [r["fail_counts"][m] / r["n"] * 100 for r in rows]) for m in keep]
    series.append(("other", "other modes", [sum(v for k, v in r["fail_counts"].items() if k not in keep) / r["n"] * 100 for r in rows]))
    for i, (m, name, vals) in enumerate(series):
        ax.barh(y, vals, 0.6, left=left, color=COL[i], label=f"{m} {name}" if m != "other" else name, edgecolor="white", linewidth=2)
        left += np.array(vals)
    ax.set_yticks(y, labels, color=INK, fontsize=8); ax.set_xlim(0, 100); ax.set_xlabel("share of all episodes, C1–C5 (%)", color=INK)
    ax.set_title("M6: failure modes per stage", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(P / "failure_modes.png", dpi=150); plt.close(fig)
    # M2 boxplots
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, name in ((axs[0], "tips", "fingertip error (mm)"), (axs[1], "wrists", "wrist error (mm)")):
        style(ax)
        bp = ax.boxplot([r[key] for r in rows], patch_artist=True, showfliers=False, widths=0.6, medianprops=dict(color=INK))
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(COL[i]); b.set_edgecolor(INK2)
        ax.set_xticks(range(1, len(rows) + 1), ["A", "B, MLP tr.", "B", "C"], color=INK); ax.set_ylabel(name, color=INK)
    axs[0].set_title("M2: tracking error per episode", color=INK, fontsize=10, loc="left")
    fig.text(0.01, 0.01, "A: against the Dex3 policy's commands; B/C: against the retargeted targets. Whiskers 1.5 IQR, outliers hidden.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(P / "tracking_error.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
