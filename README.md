# G1_29DoF: Dex3-1 → BrainCo Revo2 Touch hand retargeting and simulation fine-tuning

**Assigned task:** Skylark Labs Robotics take-home, **Assignment 1**: manipulation embodiment transfer
(bimanual object handover) from Unitree Dex3-1 hands to BrainCo Revo2 Touch hands on a fixed-base
Unitree G1_29DoF, in MuJoCo.

> Work in progress. See `PLAN.md` for the execution plan, `THIRD_PARTY.md` for provenance and `DEVIATIONS.md` for deviations and limitations.

## Quickstart
```bash
make setup && conda activate skylark
make assets test spec render
```

## Status
- [x] Official G1+Dex3 and G1+Revo2 models built and validated (`tests/test_assets.py`)
- [x] Hand spec table (1.1): `results/hand_spec.md`
- [x] Handover environment (bars, 5 eval configs, feasibility checked)
- [x] Stage 0 / A: Dex3 source policy (`checkpoints/dex3_source_v3.pt`, model card `checkpoints/dex3_source_v3.md`, Stage A results `results/eval/stageA.json`)
- [x] Stage B: retargeting only (`policies/retarget.py`, `configs/correspondence.yaml`, results `results/eval/stageB_*.json`, analysis `results/stageB_failure_analysis.md`)
- [x] Stage C: retargeting + fine-tuning: PPO residual on the frozen source and grasp-frame retargeting (`scripts/train_residual.py --grasp-frame`; robustness `results/ROBUSTNESS.md`; anticipated reviewer questions `docs/REVIEWER_QA.md`, deployed as ONE network, `checkpoints/revo2_gf_ppo_distilled/` (3 PPO seeds distilled into a single policy, chosen on a validation set), 99.3% mean success on C1–C5 and 81.1% on 7 extra held-out configurations (`configs/heldout_extended.yaml`), summary `results/stageC_summary.md`, curve `results/plots/stageC_ppo_curve.png`)
- [x] Findings log: `docs/FINDINGS.md` (major discoveries and fixes, with evidence)
- [x] Demo videos: `results/videos/before_after/` and `results/videos/stages/` (labeled, C1–C5)
- [x] Full evaluation (all metrics M1–M6): `results/RESULTS.md`, plots in `results/plots/`
- [ ] Report, architecture diagram, sim-to-real plan
