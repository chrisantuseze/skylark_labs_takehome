# Anticipated reviewer questions, with evidence

Each entry is a concern a reviewer could reasonably raise about this submission, the evidence that answers
it, and what is still a limitation. Numbers come from files in `results/`; nothing below is selected on the
test matrix unless stated.

## 1. "You did not start from a named pretrained checkpoint."
- No public Dex3 bimanual-handover checkpoint exists (DEVIATIONS D1). The recruiter gave the go-ahead on
  Dec 21 to train our own Dex3 policy as the source model.
- The source is released, versioned and frozen before any Revo2 work: `checkpoints/dex3_source_v3.pt`,
  model card `checkpoints/dex3_source_v3.md` (embodiment, 137-D observation, 26-D action, 50 Hz, task
  distribution, data and commit). No Revo2 stage changes a single source weight.

## 2. "Is Stage C just training a new policy from scratch on top?"
The assignment says training from scratch does not satisfy the central requirement. Four checks:
- **Remove the source action from Stage C at test time:** 0% on every configuration
  (`results/eval/ablation_stageC_s0_zero_source.json`). The trained correction is useless without the frozen source.
- **PPO from scratch, same reward, network, budget (10 M steps) and inputs, full action authority:**
  **0% on every configuration** (C1–C5, 150 episodes each; `results/eval/baseline_scratch_ppo_s0.json`, `checkpoints/revo2_scratch_ppo_s0`). Training success stayed at 0% for all 10 M steps; it grasps in at most 2% of episodes. With the same budget, the frozen source plus the bounded correction reaches 99.2%, so the transfer is doing the work.
- **BC from scratch** with the scripted Revo2 teacher: 70.9% mean, 15% on the held-out pose (`results/stageC_summary.md`).
- The correction is bounded (palm ±30% of the per-step limit, fingers ±0.5) and zero-initialised, so training
  starts exactly at Stage B.

## 3. "How much of the source policy is preserved (item 1.5)?"
- **Parameters:** all of them. The Dex3 network, the retargeting layer, the IK and the controllers are frozen. One new module is trained: a residual PPO policy (2×256 MLP actor and critic).
- **Behaviour:** the correction is 40% of the executed action magnitude for the deployed single model (palm 0.88, fingers 0.27; 0.40–0.56 for single PPO seeds; `results/preservation_*.json`). That is a real change, and we report it rather than hide it. Much of it removes the source's inherited waiting time (completion 1.9 s vs 5.9 s).
- **The trade-off was measured:**
  - 2 M steps: share 0.18, 91.5% success.
  - 6× residual cost: share 0.30, and the held-out pose falls to 5.3%.
  - Keeping more of the source behaviour costs generalisation on Revo2. `docs/FINDINGS.md` §12.

## 4. "Stage B was engineered until it worked: that is task-specific tuning."
- Stage B's final retargeting (`grasp_frame`) is calibrated from **Dex3 source rollouts only**: the Dex3 holding pose and holding hand posture. It uses no Revo2 data, no Revo2 reward and no policy training (DEVIATIONS L19).
- Caveat: the diagnosis that led to it looked at C1/C2 episodes; no number was tuned on them. On the training distribution (separate seeds), Stage B scores 17.5%.
- Every Stage B variant stays reported: naive and fingertip-optimisation maps 0%, chain 0%, chain_contact 0%, grasp_frame 34.1%. The mechanism of each failure is in `results/stageB_failure_analysis.md`.

## 5. "Did you select models on the test set?"
- The Stage C recipe and its 10 M-step budget were fixed before training, and the final checkpoints are used.
- Since L21, every choice between candidates uses a separate validation set (`configs/validation.yaml`): two out-of-distribution poses in directions different from C5, with their own seeds.
- Honest caveat: the *idea* of an ensemble came from the seed spread on C5. The *decision* was made on validation: single seeds 70–79% on V1, the ensemble 100%. The per-seed test results stay in the table.
- The ensemble was then distilled into **one network** (L25), with its rule written down before the run: the final distillation round is used, and it is deployed if it is within 2 points of the ensemble on validation. It scored 100 / 100%, so it was deployed. Test: 99.3% mean, C5 98.0%.

## 6. "One held-out object and one held-out pose are not enough."
- Agreed. `configs/heldout_extended.yaml` adds seven test configurations, defined by fixed rules before any policy was scored on them (L24):
  - three new objects outside the training family: an ellipsoid (a new shape class), a thin rod (radius 1.0 cm) and a tall plank;
  - four poses, each 3 cm beyond one face of the training box.
- All stages are reported, including where Stage C loses (`results/RESULTS.md`, `results/plots/heldout_extended.png`). Mean over C6–C12: A 85.6, B 17.8, **C 81.1**, teacher 81.6.
  - Stage C wins at the far pose (93 vs 54%) and the outer pose (100 vs 92%).
  - It ties on the ellipsoid and the tall plank (100%).
  - It **loses on the thin rod (39 vs 93%) and the near pose (47 vs 77%)**.
- Why: near-pose failures happen at reach and grasp (the scripted teacher is also 47% there). Thin-rod failures are drops during the two-hand hold. The single seed 0 scores 100% on the thin rod, but the averaged corrections of three seeds that grip a thin object differently do not. This is a known cost of averaging policies, and the distilled model inherits it from its teacher.
- We did not tune on these numbers. A fix would need a new held-out object to test it honestly; it is listed as future work.

## 6b. "The held-out pose is a single narrow region."
- `results/plots/generalisation_sweep.png` sweeps object yaw from −50° to +50° and object x from 0.24 to 0.42 m (training range: ±30°, 0.27–0.37 m).
- Stage C matches or beats Stage A over most of the sweep: at yaw +40° and +50°, 100% and 71% vs 79% and 4%; at x 0.42 m, 79% vs 17% (deployed single model).
- Stage C is weaker than Stage A at yaw −40° (50% vs 92%) and x 0.24 m (33% vs 79%). These are stated as limitations.

## 7. "1.7–1.9 s handovers look too fast to be physical or safe."
- The source inherited fixed waiting phases from the scripted teacher, and RL removed them. Motion speed did not rise:
  - 99th-percentile palm speed 0.57 vs 0.50 m/s (Stage A);
  - arm joint speeds are 6% of the URDF limits;
  - no joint-limit episodes;
  - median peak contact force 11 N, as in Stage A.
- The handover is genuine: both hands hold the object for a phase before the right hand releases. The env checks this, with no teleportation, and the videos show it.
- For hardware, the sim-to-real plan adds minimum dwell times and speed limits (`report/SIM2REAL.md`).

## 8. "The policy uses privileged object state from the simulator."
- Yes. It observes object pose, as the Dex3 source does. The stress tests (`results/ROBUSTNESS.md`) add perception error to the object position:

| Stage | 5 mm noise | 1 cm constant bias |
|---|---|---|
| Stage C | 99% | 94% |
| Stage A | 96% | 74% |

- The sim-to-real plan specifies the perception path and its calibration.

## 9. "Will it survive real control latency?"
- Measured, not assumed (`results/plots/stress_tests.png`):

| Added action latency | Stage A | Stage C |
|---|---|---|
| +20 ms | 92% | 98% |
| +40 ms | 9% | 78% |

- The source policy is latency-fragile, and that is inherited risk. The sim-to-real plan puts latency measurement first and adds latency randomisation in fine-tuning.
- Inference is 2.5 ms per 20 ms step for the deployed single model, single thread (the 3-model ensemble was 3.6 ms) (`results/latency_M4.json`).

## 10. "Stage C tracking error is worse than Stage B."
- It is measured against the *retargeted* fingertip and wrist targets. The residual moves the commands away from those targets on purpose, so a larger error is expected by construction (`results/RESULTS.md`, M2). Stage A and B errors are 16–21 mm fingertip and 8–10 mm wrist.

## 11. "Safety metrics: excessive contact force."
- Single Stage C seeds have excess-force steps (above 15 N) in 8.0% of episodes. The deployed single model (the distilled ensemble) has them in **0.5%** (ensemble 0.7%), against 0.4% for Stage A and 59% for the scripted Revo2 teacher.
- It drops the object in 0.1% of episodes (single seeds: 4.8%) and touches the table in 2.1% (Stage A: 7.3%). There are no joint-limit episodes.
- A force-cost training variant (hand-relative inputs plus a penalty above 12 N, `--local --force-cost 0.05`, 3 seeds) was tried as a challenger and rejected under the pre-registered rule (DEVIATIONS L21/L23). Validation V1 / V2: seeds 0 / 0, 33 / 95 and 9 / 72%; ensemble 68 / 95%, against 100 / 100% for the deployed ensemble. One seed never learned the task. Averaging seeds, and distilling the average into one network, already gives the force benefit (0.5–0.7% excess-force episodes) without the cost to success. It was not evaluated on the test set, because test numbers are not used to choose.

## 12. "Fixed base; GPU not used."
- The assignment allows a fixed base for hand and upper-body transfer, so falls do not apply. M3 reports drops, unintended contacts, force and joint limits instead.
- All learning ran on CPU (64 cores; the GPUs were taken by another job). The assignment allows CPU components. Cost is reported as CPU wall-clock time (M5).

## 13. "Two videos per configuration prove nothing."
- Agreed, which is why every claim comes from aggregate evaluation: 150 episodes per cell, Wilson intervals, 3 evaluation seeds and 3 training seeds.
- The videos are the first evaluation episodes, not hand-picked, so they include failures, for example the thin-rod and near-pose failures of the deployed model.

## 14. "Can I reproduce it?"
- Pinned `environment.yml` and `requirements.lock.txt`, pinned third-party commits (`THIRD_PARTY.md`), released checkpoints, and deterministic evaluation (identical results on re-run, checked).
- Make targets for every stage: see the README.
