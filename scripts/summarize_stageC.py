"""Stage C summary: success per config (mean over seeds of the policy; 95% Wilson CI over pooled
episodes), adaptation cost (M5) and the low-data sweep. Writes results/stageC_summary.{md,json}."""
import json, math, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
E = ROOT / "results" / "eval"
CFG = ["C1_nominal", "C2_pose_shift", "C3_physics_shift", "C4_heldout_object", "C5_heldout_pose"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def row(files):
    out = {}
    for c in CFG:
        eps = [e for f in files for e in json.loads((E / f).read_text())["configs"][c]["episodes"]]
        k = sum(e["success"] for e in eps)
        out[c] = dict(n=len(eps), success=k / len(eps), ci=wilson(k, len(eps)))
    out["mean"] = sum(out[c]["success"] for c in CFG) / len(CFG)
    return out


def meta(path):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else {}


RUNS = {
    "Stage A (Dex3 source)": (["stageA.json"], None),
    "Stage B before (chain_contact)": (["stageB_chain_contact.json"], None),
    "Stage B (grasp frame, final)": (["stageB_grasp_frame.json"], None),
    "**Stage C final: PPO residual on grasp-frame base, 3 training seeds pooled**": (["stageC_ppo_s0.json", "stageC_ppo_s1.json", "stageC_ppo_s2.json"], None),
    "Stage C, released checkpoint: seed 0": (["stageC_ppo_s0.json"], None),
    "Side experiment: 3-seed ensemble": (["stageC_ppo_ens.json"], None),
    "Side experiment: ensemble distilled into one network": (["stageC_ppo_distilled.json"], None),
    "Comparison: teacher adapter +-0.25, grasp-frame base (3 seeds)": (["stageC_adapter_s0.json", "stageC_adapter_s1.json", "stageC_adapter_s2.json"], None),
    "Comparison: teacher residual unbounded, grasp-frame base (1 seed)": (["stageC_gf_residual_s0.json"], None),
    "Comparison: teacher residual DAgger, chain_contact base (3 seeds)": (["stageC_dagger.json", "stageC_dagger_s1.json", "stageC_dagger_s2.json"],
                                           ["checkpoints/experiments/revo2_residual_bc/meta.json", "checkpoints/experiments/revo2_residual_bc_s1/meta.json",
                                            "checkpoints/experiments/revo2_residual_bc_s2/meta.json"]),
    "Baseline: Revo2 BC from scratch (2 seeds)": (["revo2_scratch_bc.json", "revo2_scratch_bc_s1.json"], None),
    "Ablation: residual ignores arm joint state (1 seed)": (["stageC_dagger_mask.json"], None),
    "Ablation: egocentric residual (2 seeds)": (["stageC_ego_s0.json", "stageC_ego_s1.json"], None),
    "Reference: Revo2 scripted expert": (["expert_revo2.json"], None),
    "Low data: residual, 150 ep/round": (["lowdata/residual_n150.json"], None),
    "Low data: scratch, 150 ep/round": (["lowdata/scratch_n150.json"], None),
    "Low data: residual, 50 ep/round": (["lowdata/residual_n50.json"], None),
    "Low data: scratch, 50 ep/round": (["lowdata/scratch_n50.json"], None),
}
res, lines = {}, ["| Run | " + " | ".join(c.split("_")[0] for c in CFG) + " | mean |", "|---|" + "---|" * (len(CFG) + 1)]
for name, (files, metas) in RUNS.items():
    if not all((E / f).exists() for f in files):
        continue
    r = row(files); res[name] = r
    cells = [f"{100 * r[c]['success']:.1f} [{100 * r[c]['ci'][0]:.0f}–{100 * r[c]['ci'][1]:.0f}]" for c in CFG]
    lines.append(f"| {name} | " + " | ".join(cells) + f" | {100 * r['mean']:.1f} |")
cost = []
for m in ["checkpoints/experiments/revo2_residual_bc_s1/meta.json", "checkpoints/experiments/revo2_residual_bc_s2/meta.json"]:
    d = meta(m)
    if "sim_steps" in d:
        cost.append(dict(run=f"teacher residual DAgger, {m.split('/')[-2]} (labels from the Revo2 scripted teacher)", sim_steps=d["sim_steps"], sim_episodes=d["sim_episodes"], wall_s=round(d["wall_s"]),
                         real_or_teleop_samples=d["real_or_teleop_samples"]))
for i in range(3):
    f = ROOT / "checkpoints" / f"revo2_gf_ppo_s{i}" / "curve.json"
    m = meta(f"checkpoints/revo2_gf_ppo_s{i}/meta.json")
    if f.exists() and m:
        c = json.loads(f.read_text())[-1]
        cost.append(dict(run=f"PPO residual seed {i} ({m.get('n_envs')} parallel envs)", sim_steps=c["steps"],
                         sim_episodes=c["episodes"], wall_s=round(c["wall_s"]), real_or_teleop_samples=0))
dm = meta("checkpoints/experiments/revo2_gf_ppo_distilled/meta.json")
if dm.get("distill"):
    h = dm["distill"]["history"]
    cost.append(dict(run="side experiment: distillation of the 3 seeds into one network (40 workers)", sim_steps=sum(x["steps_round"] for x in h),
                     sim_episodes=dm["distill"]["rounds"] * dm["distill"]["episodes_per_round"], wall_s=round(h[-1]["wall_s"]),
                     real_or_teleop_samples=dm["real_or_teleop_samples"]))
md = ["# Stage C summary", "", "Success rate (%) per config: 150 episodes (50 trials × 3 evaluation seeds) per trained policy, pooled over training seeds where several; brackets: 95% Wilson interval over the pooled episodes.", ""] + lines
md += ["", "## Adaptation cost (M5)", "", "| Run | simulated steps | simulated episodes | wall clock | real / teleop samples |", "|---|---|---|---|---|"]
md += [f"| {c['run']} | {c['sim_steps']:,} | {c['sim_episodes']:,} | {c['wall_s'] / 60:.0f} min (CPU) | {c['real_or_teleop_samples']} |" for c in cost]
(ROOT / "results" / "stageC_summary.md").write_text("\n".join(md) + "\n")
(ROOT / "results" / "stageC_summary.json").write_text(json.dumps(dict(success=res, cost=cost), indent=1))
print("\n".join(md))
