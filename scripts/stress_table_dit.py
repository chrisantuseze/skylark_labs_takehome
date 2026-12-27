"""Sim-to-real stress tests for the DiT design (diagnostics only; nothing is selected or trained on them).
Reads results/stress/dit_stage{A,B,C}__*.json and the nominal runs, writes results/ROBUSTNESS.md.
The MLP-source version (with the generalisation sweep) is in results/appendix_mlp/ROBUSTNESS.md."""
import json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; R = ROOT / "results"
CFGS = ["C1_nominal", "C2_pose_shift", "C5_heldout_pose"]
TESTS = [("latency1", "+20 ms action latency"), ("latency2", "+40 ms action latency"),
         ("obj_noise0.005", "object position noise 5 mm"), ("obj_bias0.01", "object position bias 1 cm")]
STAGES = [("A", "A: Dex3 DiT source on Dex3", "dit_stageA_eval_matrix"), ("B", "B: DiT translator only", "dit_stageB_tdit_eval_matrix"),
          ("C", "C: DPPO fine-tuned (seed 0, released)", "dit_dppo_tdit_eval_matrix")]
s = lambda d: 100 * np.mean([d[c]["summary"]["success"]["mean"] for c in CFGS])
md = ["# Robustness: sim-to-real stress tests (DiT design)", "",
      "Diagnostics only: no model was selected on these runs (selection uses `configs/validation.yaml`). "
      "C1, C2 and C5; the stressed runs use 20 trials × 3 seeds, the unstressed column is the test-matrix run (50 × 3). "
      "Latency delays every action by whole 20 ms control steps; noise is per-step Gaussian on the observed object position; "
      "bias is a fixed per-episode offset of that size. MLP-source results: `results/appendix_mlp/ROBUSTNESS.md`.", "",
      "| Stage (mean success %) | none | " + " | ".join(n for _, n in TESTS) + " |", "|---|" + "---|" * (len(TESTS) + 1)]
for k, name, nom in STAGES:
    row = [s(json.loads((R / "eval" / f"{nom}.json").read_text())["configs"])]
    row += [s(json.loads((R / "stress" / f"dit_stage{k}__{t}.json").read_text())["configs"]) for t, _ in TESTS]
    md.append(f"| {name} | " + " | ".join(f"{v:.0f}" for v in row) + " |")
(R / "ROBUSTNESS.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
