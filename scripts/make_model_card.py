"""Write the source-policy model card (assignment: "source checkpoint name, version, and
download/source link"; requirement 1.5 lists embodiment, obs/action spaces, control rate and
task distribution) from the checkpoint metadata and its Stage A evaluation.

Usage: python scripts/make_model_card.py checkpoints/dex3_source_v1.pt results/eval/stageA.json
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def obs_layout(hand: str) -> list[str]:
    sys.path.insert(0, str(ROOT))
    from envs.handover import HandoverEnv
    env = HandoverEnv(hand)
    nh, nt = env.n_hand, len(env.tip_sid["right"])
    per_side = [("arm q", 7), ("0.1 x arm qd", 7), ("hand q", nh), ("palm pos", 3), ("palm R[:, :2]", 6),
                ("10 x (palm target - palm)", 3), ("palm target rotation error", 3),
                (f"fingertips in palm frame ({nt})", 3 * nt), ("tanh(touch)", len(env.touch_adr["right"])),
                ("object pos in palm frame", 3)]
    rows = [f"| right, left | {n} | {k} |" for n, k in per_side]
    rows += ["| — | object pos, R[:, :2], 0.1 x velocity | 3 + 6 + 6 |",
             "| — | target (x, y, z), handover point | 6 |",
             "| — | holding right, holding left, object on support | 3 |",
             "| — | 10 x object half-extents | 3 |", "| — | phase one-hot | 7 |"]
    return rows


def main():
    ck, ev = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    meta = json.loads(ck.with_suffix(".json").read_text())
    rep = json.loads(ev.read_text())
    tc = meta["train_config"]
    lines = [f"# Model card: `{meta['name']}`", "",
             "Frozen Stage 0 / Stage A source policy (see DEVIATIONS.md D1: no public Dex3 bimanual "
             "checkpoint exists, so it was built and released here, recruiter-approved).", "",
             "| Field | Value |", "|---|---|",
             f"| Name / version | `{meta['name']}` |",
             f"| File | `{ck.relative_to(ROOT)}` (sha256 `{meta['sha256']}`) |",
             f"| Source | this repository, commit `{meta['git_commit']}`, `scripts/train_source.py` |",
             f"| Embodiment | {meta['embodiment']} |",
             f"| Control rate | {meta['control_hz']} Hz policy, 500 Hz physics (MuJoCo) |",
             f"| Observation | {meta['obs_dim']}-D proprioceptive + privileged object state (layout below) |",
             f"| Action | {meta['act_dim']}-D in [-1, 1]; per side: {', '.join(meta['action_layout']['per_side'])} |",
             f"| Task | {meta['task']} |",
             f"| Training distribution | objects {tc['objects']}; object xy ±{tc['obj_xy_noise']} m, yaw {tc['obj_yaw_range']} rad; "
             f"target ±{tc['target_noise']} m; mass ×{tc['mass_scale']}; friction {tc['friction']}; actuator gain ×{tc['actuator_gain_scale']} |",
             f"| Method | {meta['method']}; {meta['n_expert_episodes']} expert episodes (DART noise {meta['dart_noise']}), "
             f"{meta['rounds']} DAgger rounds × {meta['n_dagger_episodes_per_round']} episodes |",
             f"| Dataset | {meta['samples']} (obs, action) pairs, sha256 `{meta['data_sha256'][:16]}…` |",
             "| Architecture | MLP 3 × 512, LayerNorm + SiLU, tanh output; observation normalisation stored in the checkpoint |",
             "| Status | **frozen**: never updated by Stages B or C (Stage C trains a separate residual) |", "",
             "## Training history", "", "| Round | Samples | Student success (train distribution) |", "|---|---|---|"]
    lines += [f"| {h['round']} | {h['samples']} | {h['student_success']:.3f} |" for h in meta["history"]]
    lines += ["", f"## Stage A evaluation ({rep['trials']} trials × {len(rep['seeds'])} seeds per config)", "",
              "| Config | Success | Grasp | Handover | Drop | Hand–hand contact | Fingertip err (mm) | Wrist err (mm) |",
              "|---|---|---|---|---|---|---|---|"]
    for c, v in rep["configs"].items():
        s = v["summary"]
        f = lambda k, p=2: f"{s[k]['mean']:.{p}f} ± {s[k]['std']:.{p}f}"
        lines.append(f"| {c} | {f('success')} | {f('grasp_success')} | {f('handover_success')} | {f('drop')} | "
                     f"{f('hand_hand_contact')} | {f('tip_err_mm', 1)} | {f('wrist_err_mm', 1)} |")
    lines += ["", "## Observation layout", "", "| Side | Block | Dim |", "|---|---|---|", *obs_layout(meta["hand"]), "",
              "## Limitations", "",
              "- Privileged object state (pose and velocity); hardware needs a pose estimator.",
              "- Learned from a scripted teacher (89.6% over the training distribution); it inherits the teacher's grasp strategy and failures.",
              "- Fixed-base robot; simulation only."]
    out = ck.with_suffix(".md")
    out.write_text("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
