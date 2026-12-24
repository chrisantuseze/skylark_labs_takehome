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
  **0% on every configuration** (C1–C5, 150 episodes each; `results/eval/baseline_scratch_ppo_s0.json`, `checkpoints/experiments/revo2_scratch_ppo_s0`). Training success stayed at 0% for all 10 M steps; it grasps in at most 2% of episodes. With the same budget, the frozen source plus the bounded correction reaches 93.7% over 3 seeds (97.1% for the released seed 0), so the transfer is doing the work.
- **BC from scratch** with the scripted Revo2 teacher: 70.9% mean, 15% on the held-out pose (`results/stageC_summary.md`).
- The correction is bounded (palm ±30% of the per-step limit, fingers ±0.5) and zero-initialised, so training
  starts exactly at Stage B.

## 3. "How much of the source policy is preserved (item 1.5)?"
- **Parameters:** all of them. All 612,378 Dex3 network parameters (4 linear layers + 3 LayerNorms + stored normalisation), the retargeting layer, the IK and every controller are unchanged. One new module is trained: the residual actor `policy_net.0` (185→256), `policy_net.2` (256→256), `action_net` (256→24), 119,576 parameters. Its critic (113,665 parameters) is used only during training. No adapter is inserted into the source and no head is replaced (report §3).
- **Behaviour:** the correction is 40% of the executed action magnitude for the released seed 0 (palm 0.87, fingers 0.27; 0.40–0.56 across the 3 seeds; `results/preservation/preservation_*.json`). That is a real change, and we report it rather than hide it. Much of it removes the source's inherited waiting time (completion 1.7 s vs 5.9 s).
- **The trade-off was measured:**
  - 2 M steps: share 0.18, 91.5% success.
  - 6× residual cost: share 0.30, and the held-out pose falls to 5.3%.
  - Keeping more of the source behaviour costs generalisation on Revo2. `docs/FINDINGS.md` §12.

## 4. "Stage B was engineered until it worked: that is task-specific tuning."
- Stage B's final retargeting (`grasp_frame`) is calibrated from **Dex3 source rollouts only**: the Dex3 holding pose and holding hand posture. It uses no Revo2 data, no Revo2 reward and no policy training (DEVIATIONS L19).
- Caveat: the diagnosis that led to it looked at C1/C2 episodes; no number was tuned on them. On the training distribution (separate seeds), Stage B scores 17.5%.
- Every Stage B variant stays reported: naive and fingertip-optimisation maps 0%, chain 0%, chain_contact 0%, grasp_frame 34.1%. The mechanism of each failure is in `results/failures/stageB_failure_analysis.md`.

## 5. "Did you select models on the test set?"
- The Stage C recipe and its 10 M-step budget were fixed before training, and the final checkpoints are used.
- Since L21, every choice between candidates uses a separate validation set (`configs/validation.yaml`): two out-of-distribution poses in directions different from C5, with their own seeds.
- The released checkpoint is seed 0, named the export as the first run before any test result existed (FINDINGS §12). Validation does not separate the three seeds (V1 / V2 means 87.5 / 88.0 / 85.0%).
- Seed 0 also happens to score best of the three on the test sets. That is why the **headline is the pooled 3-seed result** (93.7%), with seed 0 shown alongside, not instead.
- Side experiments (an ensemble, and its distillation) were selected on validation under rules written before each run (L21, L25). They were then set aside for simplicity (L26, §15 below), and their numbers stay reported.

## 6. "One held-out object and one held-out pose are not enough."
- Agreed. `configs/heldout_extended.yaml` adds seven test configurations, defined by fixed rules before any policy was scored on them (L24):
  - three new objects outside the training family: an ellipsoid (a new shape class), a thin rod (radius 1.0 cm) and a tall plank;
  - four poses, each 3 cm beyond one face of the training box.
- All stages are reported, including where Stage C loses (`results/RESULTS.md`, `results/plots/heldout_extended.png`). Mean over C6–C12: A 85.6, B 17.8, **C 78.1 (3 seeds pooled; seed 0: 86.9)**, teacher 81.6.
  - Stage C wins at the far pose (68 vs 54%) and the outer pose (96 vs 92%).
  - It ties on the ellipsoid and the tall plank (98–100%).
  - It **loses at the near pose (42 vs 77%)**, and on the thin rod it depends on the seed (100 / 67 / 41%, against 93% for A).
- Why: near-pose failures happen at reach and grasp (the scripted teacher is also 47% there). Thin-rod failures are drops during the two-hand hold, and the three seeds grip a thin object differently.
- We did not tune on these numbers. A fix would need a new held-out object to test it honestly; it is listed as future work.

## 6b. "The held-out pose is a single narrow region."
- `results/plots/generalisation_sweep.png` sweeps object yaw from −50° to +50° and object x from 0.24 to 0.42 m (training range: ±30°, 0.27–0.37 m).
- Stage C matches or beats Stage A over most of the sweep: at yaw +40° and +50°, 100% and 58% vs 79% and 4%; at x 0.42 m, 75% vs 17% (released seed 0).
- Stage C is weaker than Stage A at yaw −40° (29% vs 92%) and x 0.24 m (54% vs 79%). These are stated as limitations.

## 7. "1.7–1.9 s handovers look too fast to be physical or safe."
- The source inherited fixed waiting phases from the scripted teacher, and RL removed them. Motion speed did not rise:
  - 99th-percentile palm speed 0.57 vs 0.50 m/s (Stage A);
  - arm joint speeds are 6% of the URDF limits;
  - no joint-limit episodes;
  - median peak contact force 9–11 N, as in Stage A.
- The handover is genuine: both hands hold the object for a phase before the right hand releases. The env checks this, with no teleportation, and the videos show it.
- For hardware, the sim-to-real plan adds minimum dwell times and speed limits (`report/SIM2REAL.md`).

## 8. "The policy uses privileged object state from the simulator."
- Yes. It observes object pose, as the Dex3 source does. The stress tests (`results/ROBUSTNESS.md`) add perception error to the object position:

| Stage | 5 mm noise | 1 cm constant bias |
|---|---|---|
| Stage C (seed 0) | 91% | 81% |
| Stage A | 96% | 74% |

- The sim-to-real plan specifies the perception path and its calibration.

## 9. "Will it survive real control latency?"
- Measured, not assumed (`results/plots/stress_tests.png`):

| Added action latency | Stage A | Stage C |
|---|---|---|
| +20 ms | 92% | 92% |
| +40 ms | 9% | 72% |

- The source policy is latency-fragile, and that is inherited risk. The sim-to-real plan puts latency measurement first and adds latency randomisation in fine-tuning.
- Inference is 2.9 ms per 20 ms step for the released model, single thread (`results/latency_M4.json`).

## 10. "Stage C tracking error is worse than Stage B."
- It is measured against the *retargeted* fingertip and wrist targets. The residual moves the commands away from those targets on purpose, so a larger error is expected by construction (`results/RESULTS.md`, M2). Stage A and B errors are 16–21 mm fingertip and 8–10 mm wrist.

## 11. "Safety metrics: excessive contact force."
- Excess-force episodes (above 15 N): released seed 0 **0.7%**, the 3 seeds pooled 8.0% (seed 2: 16%), Stage A 0.4%, scripted Revo2 teacher 59%.
- Seed 0 drops the object in 1.5% of episodes (pooled 4.8%) and touches the table in 2.1% (Stage A: 7.3%). There are no joint-limit episodes.
- Force is the metric that varies most across seeds. A force limit belongs in the controller on hardware (`report/SIM2REAL.md` §4), not only in training.
- A force-cost training variant (hand-relative inputs plus a penalty above 12 N, `--local --force-cost 0.05`, 3 seeds) was tried as a challenger and rejected under the pre-registered rule (DEVIATIONS L21/L23). Validation V1 / V2: seeds 0 / 0, 33 / 95 and 9 / 72%; ensemble 68 / 95%, against 87.5% mean for seed 0 of the L20 recipe. One seed never learned the task. It was not evaluated on the test set, because test numbers are not used to choose.

## 12. "Fixed base; GPU not used."
- The assignment allows a fixed base for hand and upper-body transfer, so falls do not apply. M3 reports drops, unintended contacts, force and joint limits instead.
- All learning ran on CPU (64 cores; the GPUs were taken by another job). The assignment allows CPU components. Cost is reported as CPU wall-clock time (M5).

## 13. "Two videos per configuration prove nothing."
- Agreed, which is why every claim comes from aggregate evaluation: 150 episodes per cell, Wilson intervals, 3 evaluation seeds and 3 training seeds.
- The videos are the first evaluation episodes, not hand-picked, so they include failures, for example C5 and near-pose failures of the released model.

## 14. "Can I reproduce it?"
- Pinned `environment.yml` and `requirements.lock.txt`, pinned third-party commits (`THIRD_PARTY.md`), released checkpoints, and deterministic evaluation (identical results on re-run, checked).
- Make targets for every stage: see the README.

## 15. "Why one PPO run, when an ensemble scored higher?"
- The assignment asks for simplicity, reproducibility and an exact statement of what is updated. One run is one command, one network and one set of weights to audit.
- The ensemble and its distillation raise C5 from 72.9% (pooled) to 96.7–98.0%. But they lose the thin rod (29–39% vs 100% for seed 0), because averaging incompatible grips weakens the grip.
- Neither is clearly better across all 12 configurations. Both are kept and reported as a side experiment (`docs/FINDINGS.md` §13–16, DEVIATIONS L22, L25, L26), with their checkpoints and videos.

## 16. "How different is the fine-tuned system from the source?"
- **Weights:** the source is byte-identical. The only new weights are the 119,576-parameter residual actor.
- **Actions:** the correction is 40% of the executed action (palm 0.87, fingers 0.27). It is zero-initialised and bounded (palm ±0.3, fingers ±0.5 of the command range), so Stage C starts exactly at Stage B.
- **Behaviour:** the same phase sequence, with the source's fixed waits removed (5.9 → 1.7 s). It is 0% without the source action and 0% when trained without the source.

## 17. "Why is the source a plain MLP and not a diffusion or transformer policy?"
- **The input is a state vector, not images.** The 137-D observation (joints, palm poses, touch, object pose and size, phase) needs no image encoder or attention over tokens. A 3 × 512 MLP with LayerNorm (612 k parameters, `policies/mlp.py`) is the usual choice for state-based behaviour cloning and RL.
- **The demonstrations are unimodal.** They come from one deterministic scripted expert, so each state has one correct action. Diffusion and flow-matching heads earn their cost when demonstrations are multimodal, as human teleoperation is. Here a regression head loses nothing.
- **DAgger handles compounding error.** Action chunking is the other main reason to use those heads. With an expert that can label any state, DAgger fixes compounding error directly, without chunking.
- **It keeps item 1.5 exact.** One network with three hidden layers is easy to freeze, checksum and describe. Stage B wraps it without changing a weight, and Stage C adds a separate 120 k-parameter residual on top.
- **It is fast.** Inference takes about 0.5 ms on one CPU core, which leaves the 20 ms control period for IK, retargeting and the residual.
- **Limitation.** With a source trained on human teleoperation, we would use an action-chunking flow or diffusion head, as GR00T does. The Assignment 2 pipeline uses that kind of head.
