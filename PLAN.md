# Skylark Labs Take-Home: Execution Plan

**Assignment 1: Dex-to-BrainCo Revo2 Touch hand retargeting and simulation fine-tuning (Unitree G1_29DoF)**
**Deadline:** Sunday, Dec 27, 2026. **Time available:** about 6 working days (Dec 21 to Dec 27).
**Assignment 2 (bonus, design write-up only):** optional, only if Day 6 has slack.

---

## Progress log
- **Dec 21 (Day 0), done:** repo skeleton, pinned third-party repos (`THIRD_PARTY.md`). **Official Unitree models found for both hands** (`unitree_ros`: `g1_29dof_with_hand.urdf` for Dex3, `g1_29dof_mode_15_brainco_hand.urdf` for Revo2), so the Revo2 fallback is not needed. `scripts/build_assets.py` builds both MJCFs (couplings, actuators, sites, touch sensors, contact fixes). All 7 asset tests pass. Headless EGL render works (`results/analysis/hands_compare.png`). Spec table generated (`results/analysis/hand_spec.md`). Both hands run 100 Hz command loops on the real robot (from Unitree code).
- **First morphology finding:** Revo2 palm-to-fingertip distance is 8–9 cm vs about 12 cm for Dex3, and the Revo2 thumb collides with the index finger at high closure. Expect fingertip-retargeting workspace clipping in Stage B.
- **Dec 21 (Day 1, started early), done:** handover env (gymnasium, both hands, potential-based phase reward, event logging for M2/M3), 5 eval configs, 19 tests passing, grasp feasibility sweep and fingertip workspace figure.
  - **Parallel-worker lessons:** use the `spawn` start method (forked workers deadlock), set `OMP_NUM_THREADS=1`, and load the cached `.mjb` scene. Compiling meshes from NFS in every worker made a 3 s job take 7 min.
  - **Dex3 expert postures** (pre-grasp, pinch) are in `scripts/grasp_feasibility.py`, ready for Day 2.
- **Dec 21, PDF cross-check:** re-read the assignment against the work so far. Fixed:
  - 1.2 hand replacement is now done by us. Revo2 hands are grafted onto the same G1 body as Dex3 and verified against Unitree's combined model to < 0.1 mm. The two Unitree URDFs turned out to use different G1 body revisions, which would have confounded A vs B.
  - Dex3 uses Unitree's real PD gains, and URDF velocity limits are now enforced. Torque limits were already active.
  - Revo2 Touch vs Basic is documented.
  - Every deviation and limitation now lives in `DEVIATIONS.md`.
- **Source-checkpoint question resolved (Dec 21):** we emailed the recruiter, who gave the go-ahead to train our own Dex3 policy as the source model (Track A: self-built, documented, frozen Dex3 source policy as Stage 0).
- **Dec 21 (Day 2, started early): scripted expert.** Getting a grasp that lifts took several fixes, each found by tracing or rendering a failure:
  - Bars on the bare table can't be wrapped (the fingers can't get below the centre line) → objects rest on a 4 cm cradle stand under their middle (DEVIATIONS D4).
  - Mesh convex hulls gave flickering edge contacts → fitted primitive collision geometry for both hands (L6).
  - The pinch posture brings all three tips to one point, so the thumb swung over the bar into the index finger → **aperture grasp**: a chain of postures from 8 cm to 0.5 cm thumb–finger aperture at constant depth (`configs/grasp_postures.json`). This replaces the planned PCA grasp synergy from Unitree's datasets: a kinematic chain is reproducible and needs no external data.
  - The left hand's approach swept through the held bar → vertical-first approach.
  - The bar sagged in the right hand while it waited → the grasp frame follows the bar's actual axis (yaw and pitch), and the left hand pre-positions early.
  - Released rods rolled off the stand → cradle lips; and the placement check now treats a rod's roll about its axis as a symmetry.
  - Result: **expert 89.6%** over the training distribution (bar 88%, plank 98%, rod 93%, thick rod 80%).
  - C5 redefined before any policy was evaluated (L11): +35 to +45° yaw was beyond the right arm's reach.
- **Dec 21 (Day 2), source policy and Stage A done.**
  - BC on 1000 expert episodes → student 87.3%. DAgger round 1 → 89.0%; rounds 2–3 degraded (77.3%, 34.0%) because the expert's labels depend on hidden stage state. Round 1 frozen as `checkpoints/experiments/dex3_source_v1.pt` (model card `checkpoints/experiments/dex3_source_v1.md`).
  - **Stage A** (`results/eval/stageA.json`): C1 100%, C2 94.0%, C3 89.3%, C4 0% (capsule grasped every time, dropped at the handover), C5 62.7%. Teacher reference (`results/eval/expert_dex3.json`): 100 / 96.7 / 98.0 / 66.7 / 80.7%.
  - `scripts/eval_policy.py` has an agent registry ready for the Stage B/C agents and logs every assignment metric, including fingertip and wrist tracking error.
- **Dec 21 (Day 2, revisited): DAgger diagnosis, C4 fix, `dex3_source_v2`.**
  - C4 (v1 0%): the student grasped and handed over the capsule but never opened the right hand. Added object-size randomisation, the task phase and time-in-phase to the observation, and an observable release trigger in the expert (DEVIATIONS L13).
  - Found and fixed a teacher bug: under student roll-in, 24.5% of holding steps were labelled more open than the hand. Labels now follow the measured hand state; 0.0% after the fix, expert unchanged (85.8%).
  - DAgger still degrades (v3a step mixing 0.85 → 0.78 → 0.51; v3b switch + warm start 0.87 → 0.44 → 0.13 → 0.16). Cause: the stateful expert's labels on student-driven states are inconsistent (DEVIATIONS L12). BC+DART round 0 frozen as `checkpoints/experiments/dex3_source_v2.pt` (model card `checkpoints/experiments/dex3_source_v2.md`); v1 superseded.
  - **Stage A (v2)**: C1 100%, C2 90.7%, C3 91.3%, **C4 82.0%** (was 0%), C5 57.3% (grasp 84%). Teacher: 100 / 95.3 / 98.7 / 59.3 / 72.7%.
- **Dec 22 (overnight): DAgger fixed, C5 fixed, `dex3_source_v3` frozen. Day 2 ✅ DONE.**
  - DAgger: a memoryless expert (`policies/expert_markov.py`) only reached 58–72%; intervention-style DAgger (student drives, expert takes over, keep expert steps of successful episodes) improves the student instead of degrading it (DEVIATIONS L12).
  - C5: two causes found by tracing. (1) Rotation-target wind-up in the controller made the arm sink while lifting at the far pose (expert C5 72.7 → 96.7%) (L14). (2) The student's closing decision keyed on arm joint angles; v3 ignores them (L15).
  - Also fixed: stale contact flags at reset (evaluation is now deterministic) and left-hand slips after the handover (expert squeeze +0.2 rad).
  - **Stage A (v3)**: C1 100%, C2 97.3%, C3 98.0%, **C4 100%**, **C5 93.3%**. Teacher: 100 / 98.0 / 100 / 98.7 / 96.7%. Training distribution: student 96.0%, teacher 93.8%.
- **Dec 22 (overnight): Day 3 ✅ DONE: retargeting layer, Stage B, failure analysis.**
  - `policies/retarget.py` with five variants: naive joint map; fingertip least squares (`opt`, ring/pinky follow or tucked); grasp-synergy `chain` map; `chain_contact` (the policy is shown a closed Dex3 hand while the Revo2 hand holds). Correspondence in `configs/correspondence.yaml`, including a virtual-palm offset that preserves the grasp frame (difference of the aperture-grasp depths).
  - Found and fixed a Day 1 bug: the single-start Revo2 posture search had converged to a thumb 9 cm lateral to the fingers (no opposition). With a second start (thumb metacarpal fully rotated) the thumb opposes under the palm. The Revo2 scripted expert went from 1% to **100 / 92 / 76 / 100 / 69%** on C1–C5: the task is feasible on Revo2.
  - **Stage B: 0% success for every variant** (750 episodes each). naive and opt never approach: their inverse maps show the policy a hand it never saw. `chain` approaches and grasps (98% touch, 85% hold) but the Dex3 policy waits for a grasp-completion cue (closure progress ≈ 8) that Revo2 fingers, stalled on the bar at ≈ 6, never produce. `chain_contact` supplies the cue (23% reach the lift phase), but the grip it then commands is too weak. Write-up: `results/failures/stageB_failure_analysis.md`; automatic F1–F10 classification: `scripts/failure_analysis.py`.
- **Dec 22 (overnight): Day 4 ✅ DONE: Stage C.**
  - **PPO residual (planned method): 0% success.** Three reward configurations, up to 6.2 M env steps and 11 k episodes (`checkpoints/revo2_residual_s0/curve.json`). Run 1 was reward hacking: the action-rate cost of the exploration noise (≈ −4.8 per episode) exceeded the −2 drop penalty, so dropping early paid. Later runs fixed that (no action-rate term, drop −5, smaller residual cost); the return rose (−2.5 → +1.5) and drops fell (40% → 9%), but no episode got past the lift. A sparse-success, contact-rich transition was not found by Gaussian exploration within this budget.
  - **Residual DAgger (adopted, DEVIATIONS L18).** The source policy and the retargeting are frozen; a residual MLP (3×512, input = source observation + source action + Revo2 hand state) is trained by intervention DAgger toward the Revo2 reference controller (L17). Over 3 seeds: **C1 100, C2 81.8, C3 76.7, C4 98.9, C5 38.9%** (seed range on C5: 25–54%), from 0% in Stage B. Cost per seed ≈ 1.1 M simulated steps and 3,200 episodes, about 42 min on 18 CPU workers, with 0 real or teleop samples.
  - **Does the source policy matter?** A from-scratch Revo2 BC with the same teacher and budget reaches 84 / 85 / 73 / 97 / **15%** (2 seeds). At full budget the residual is ahead mainly on the held-out pose (39 vs 15%). At low data the gap is large: with 150 episodes per round (450 teacher episodes), residual 40.9% mean vs scratch 12.7%; with 50 per round, 11.3% vs 0.3%. That is the low-data evidence (`results/stageC_summary.md`).
  - Ablation: zeroing either the palm or the hand half of the residual at test time gives about 0% (C1 and C5). Both corrections are needed.
  - Ablation: masking the arm joint state in the residual's input (the fix that lifted Stage A's C5) does not help here: 77 / 73 / 55 / 45 / 51% (mean 60 vs 79%). Not adopted. The C5 gap follows the teacher, which itself reaches only 69% on C5. The teacher is not tuned on C5, because that would leak the held-out pose.
  - Ablation: an *egocentric* residual (world-frame positions and rotations masked; object, target and handover poses given in the palm frame, `--rel-features`) reaches 100 / 84.0 / 71.0 / 94.7 / 43.0% (2 seeds, mean 78.5%), within noise of the default (79.2%). C5 is not limited by world-frame inputs. Not adopted.
  - M5 plot: `results/plots/stageC_m5.png` (`scripts/plot_stageC.py`): per-round success vs teacher episodes, and matrix success vs data budget.
  - Exported Stage C checkpoint: `checkpoints/experiments/revo2_residual_bc/` (seed 0: chosen because it was the first run, not by test score; the reported Stage C numbers pool all 3 seeds). M4 latency: `results/latency_M4.json` (Stage C policy ≈ 3.2 ms per 20 ms control step, single thread, machine under load).
- **Dec 22 (day): Stage B fixed, Stage C redone.** Full record: `docs/FINDINGS.md` (entries 8, 10–12).
  - **Stage B 0% → 24.0 / 26.7 / 28.0 / 73.3 / 18.7%** with grasp-frame retargeting. The Revo2 grip twists the bar 30–55° in the hand, and the held-hand posture shown to the policy lacked the Dex3 squeeze. Found by comparing the policy's inputs on Revo2 vs Dex3 at the same moment of the task. Calibration from Dex3 source rollouts only (DEVIATIONS L19).
  - Teacher-trained Stage C variants on the new base: adapter ±0.25 60.6% mean (3 seeds); unbounded 67.6% (1 seed); fingers-only worse than Stage B. The teacher pulls toward its own strategy (preservation: palm corrections 1.07–1.25× the commands).
  - **Stage C = PPO residual on the grasp-frame base** (no teacher; source and retargeting frozen; bounded, zero-initialised correction). It works now because Stage B already succeeds sometimes, which gives the reward a signal. Seed 0 at the pre-registered 10 M steps: **100 / 96.0 / 100 / 100 / 89.3%** (mean 97.1%; Stage A 97.7%). **3 seeds: 100 / 95.8 / 100 / 100 / 72.9% (mean 93.7%)**; C5 is seed-dependent (89.3 / 70.7 / 58.7).
  - Preservation is measured and reported as a trade-off: the share of the action that is correction was 0.18 at 2 M steps and 0.40–0.56 at 10 M (larger than the teacher residuals). A 6× residual-cost run (0.03) gives share 0.30 and 100 / 99.3 / 100 / 100% on C1–C4 but 5.3% on C5: less correction loses the held-out pose. Default kept.
  - Completion 1.7 s vs 5.9 s (RL removed the inherited waits; palm speed unchanged); lower contact forces.
  - Videos: `results/videos/before_after/` (Stage A | Stage B before | Stage B after) and `results/videos/stages/` (A | B | C), C1–C5 × 2 episodes each, rendered on the CPU (`scripts/render_videos.py`).
- **Dec 22, PDF cross-check #2 (before Day 5).** Re-read every section of the assignment against the repo. Done or covered: 1.1–1.6, Stages A/B/C, ≥ 3 configurations reported in aggregate, M1–M6, the assignment-specific metrics, labeled videos for every configuration, the exported checkpoint, failure analysis, and deviations. Still open, all scheduled for Day 6:
  - **Repository URL:** the repo has no remote yet. It needs a GitHub (or similar) repo before submission.
  - Architecture diagram, technical report (`report/REPORT.md`), sim-to-real plan (`report/SIM2REAL.md`).
  - Reproducibility: `make eval-A eval-B eval-C` targets and a clean-clone test; README run instructions for training and evaluation.
  - Model card for the exported Stage C checkpoint (`checkpoints/revo2_gf_ppo_s0`) and a final pass on `THIRD_PARTY.md` licences.
  - The PDF says learning *may* need a GPU; all learning here ran on CPU (allowed: "CPU components are acceptable"). Stated in the report.
- **Dec 22: Day 5 ✅ DONE: full evaluation table and plots.** `results/RESULTS.md` (`scripts/make_results.py`) reports M1 per configuration with Wilson intervals, grasp/handover/task success, drops, unintended contacts, excess force, joint limits, fingertip and wrist error, completion time, latency (M4, re-measured for the final Stage B and C agents), cost (M5) and failure modes per stage (M6). Plots: `results/plots/success_by_stage.png`, `failure_modes.png`, `tracking_error.png`, `stageC_ppo_curve.png`.
- **Dec 22 (night): optimisation and reviewer-proofing after Day 5.** Stage C is deployed as a 3-seed ensemble selected on a separate validation set (DEVIATIONS L21/L22): C5 goes from 72.9% to 96.7%, mean 99.2%, excess-force episodes from 8.0% to 0.7%. A challenger with hand-relative inputs and a force cost was rejected on validation (L23). Ablations: PPO from scratch with the same budget and source removed at test time both score 0%. Robustness sweep and stress tests are in `results/ROBUSTNESS.md`; answers to anticipated questions are in `docs/REVIEWER_QA.md`.
- **Dec 23: a single deployed model and a broader held-out test.**
  - The ensemble is distilled into one network (L25). Validation 100 / 100%; test 99.3% mean, C5 98.0%; inference 2.5 ms; 78% at +40 ms latency. Deployed: `checkpoints/experiments/revo2_gf_ppo_distilled`.
  - Extended held-out set (L24): three new objects and four new poses, all stages reported. C 81.1% against A 85.6% and B 17.8%. C wins at the far and outer poses and loses on the thin rod and the near pose (FINDINGS §15).
  - Hard-coded absolute paths removed from `measure_latency.py` and `calibrate_dex3_hold.py`.
  - Videos re-rendered for C1–C12.
- **Dec 23: Day 6 ✅ (except submission).** Pushed to the public GitHub repo. Report (`report/REPORT.md`, 5-page PDF), architecture diagram, sim-to-real plan, Makefile targets for every stage (QUICK mode), model card for the deployed Stage C, Python licence pass in `THIRD_PARTY.md`. Clean-clone test: 24 tests pass; quick A/B/C evaluation reproduces the committed episodes.
- **Dec 23: Stage C released as one PPO run (L26).**
  - The ensemble and distillation are moved to a side experiment, kept with their checkpoints and videos (`results/videos/stages_ensemble/`, `stages_distilled/`).
  - Headline: 3 training seeds pooled (C1–C5 93.7%, extended 78.1%). Released checkpoint: seed 0 (97.1%, 86.9%), with its own model card.
  - The report now states exactly which layers are updated: 119,576-parameter residual actor trained; 612,378 source parameters frozen; critic used in training only.
  - Seed-0 stress tests added; stage videos re-rendered with seed 0.

## 0. What the graders actually reward

The PDF's "Evaluation emphasis" section tells us how to spend the time:

1. **Rigorous A/B/C comparison** across at least 3 configurations, reported in aggregate. *"A smaller system with rigorous comparisons is preferable to a broad system supported only by a successful demonstration video."*
2. **Explaining why retargeting succeeds or fails before fine-tuning.** Stage B failure analysis counts for as much as Stage C success.
3. **No hard-coding to one trajectory.** Randomized object poses, a held-out object, and a closed-loop policy.
4. **Reproducibility.** Pinned environment, one command per stage, released checkpoints.
5. **Correct adaptation.** We must state exactly what was frozen, retargeted, replaced, and fine-tuned. Training the target policy from scratch fails the central requirement.

So the plan keeps the system small (fixed-base G1, state-based policy, MuJoCo) and spends its effort on the evaluation matrix, the retargeting analysis, and the write-up.

---

## 1. Key decisions (recommended defaults)

| Decision | Recommendation | Why |
|---|---|---|
| Simulator | **MuJoCo 3.x (CPU)**, already installed (3.5.0) | The machine has 3× Tesla T4 GPUs and 64 CPU cores. Isaac Sim on a T4 is slow and fragile. MuJoCo's contact model is good for dexterous grasping, Unitree and Menagerie ship G1 MJCF files, and 64 cores give plenty of parallel rollouts. GPUs are used only for network training. |
| Base | **Fixed pelvis** (the PDF explicitly allows this) | Isolates hand and upper-body transfer. Legs are locked, waist is locked or held by PD. |
| Policy input | **State-based** (proprioception + object pose + target pose + phase/contact flags) | Avoids a visual sim-to-sim gap that would hide the embodiment gap we are supposed to measure. |
| Policy output | **Wrist SE(3) targets (×2) + hand command in source-hand space + arm joint deltas** | Gives a clean seam for the retargeting layer between policy and robot. |
| Task | **Bimanual handover** (the example task): right hand grasps, hands over to the left hand, right hand releases, left hand places at a target | It's the task they suggested and it stresses grasp, re-grasp, and release, which is exactly where 3-finger vs 5-finger morphology differs. |
| Source hand | **Unitree Dex3-1** (7 DoF: thumb 3, index 2, middle 2; 33 tactile sensors; hybrid force/position control) | It's the Unitree-native source hand, and G1+Dex3 MJCF exists. |
| Target hand | **BrainCo Revo2 Touch** (11 joints, 6 active: thumb 2 active + 1 passive, 4 fingers × 1 active with coupled distal joints; fingertip tactile) | Required by the assignment. |
| Fine-tuning | **Frozen source trunk + zero-initialized residual adapter head (PPO), KL/BC-regularized toward the retargeted action** | Preserves the source policy as much as practical (1.5) and makes the "which layers were updated" story unambiguous. |

### Source-policy decision (resolved Dec 21)

The PDF requires a **named pretrained checkpoint**. Research so far found **no public Dex3 bimanual-handover checkpoint that runs in a sim**:

- Unitree publishes **real-world** G1_Dex3 LeRobot datasets (ObjectPlacement, PickBottle, BlockStacking, ToastedBread, ...) but no Dex3 policy checkpoints and no official Dex3 sim dataset.
- NVIDIA GR00T N1.6/N1.7 has G1 checkpoints (e.g. `GR00T-N1.6-G1-PnPAppleToPlate`, a single-arm pick-place, vision-based, 3B parameters). It runs in GR00T's own sim stack, is not bimanual, is heavy to fine-tune on a T4, and its N1.5/N1.6 license is non-commercial.

**Recommended path (Track A):** build the Dex3 source policy as an explicit, documented "Stage 0" in our MuJoCo environment, release it as a versioned checkpoint, and treat it as frozen from then on. Use Unitree's real `G1_Dex3_*` datasets as a **named, versioned motion prior** for Dex3 hand closure (a PCA grasp synergy), so the source policy grounds in existing Dex3 data. State this clearly as a deviation, citing the PDF's own clause: *"If a named checkpoint is unavailable or incompatible, document the limitation and use the closest reproducible public equivalent; adaptation and comparison requirements stand."*

**Alternative (Track B, higher risk):** start from the GR00T N1.6 G1 checkpoint, make it work with Dex3 in its native sim, then swap hands there. This uses an official named checkpoint, but there is high risk of not finishing in 6 days on T4 GPUs, and the task is single-arm. Not recommended as the primary path. It could be mentioned as future work, or run as a zero-shot data point if time allows.

> **Resolved Dec 21: Track A.** The recruiter was emailed on Dec 21 and gave the go-ahead to train our own Dex3 policy as the source model. It is released as a versioned checkpoint (`checkpoints/dex3_source_v3.pt`) and frozen for all retargeting and fine-tuning (DEVIATIONS D1). Track B is not pursued.

---

## 2. System architecture (becomes the required diagram)

```
                    ┌──────────────────── Evaluation harness ─────────────────────┐
                    │ config sampler (object, pose, mass/friction, seed) → N trials │
                    │ metrics logger (M1–M6 + task-specific) → CSV/W&B → plots      │
                    └───────────────────────────┬──────────────────────────────────┘
                                                │ reset / episode
 ┌──────────────┐  obs_src   ┌──────────────────┴───────────┐  a_src (Dex3 space)
 │ Obs adapter  │──────────▶│  Source policy π_src (FROZEN)  │──────────┐
 │ Revo2→Dex3   │            │  MLP trunk + action head        │          │
 │ (inverse     │            └────────────────────────────────┘          ▼
 │  retarget)   │                     ▲ (Stage C only)          ┌──────────────────┐
 └──────▲───────┘                     │ residual Δa             │ Retargeting layer │
        │                    ┌────────┴─────────┐               │ • wrist: frame    │
        │                    │ Residual adapter  │──────────────▶│   offset + G1 IK  │
        │                    │ (TRAINED, PPO)    │               │ • hand: fingertip │
        │                    └───────────────────┘               │   opt → 6 Revo2   │
        │                                                        │   actuators       │
        │                                                        └────────┬─────────┘
        │  q, dq, tactile, object pose                                     │ joint targets
 ┌──────┴─────────────────────────────────────────────────────────────────▼─────────┐
 │ MuJoCo: G1_29DoF (fixed pelvis) + Revo2 Touch L/R, PD actuators @ 500 Hz physics,  │
 │ policy @ 50 Hz, hand coupling via equality constraints, touch sensors on tips      │
 └────────────────────────────────────────────────────────────────────────────────────┘
```

Stage A uses the same loop with the Dex3 model and identity retargeting.

---

## 3. Day-by-day schedule

### Day 0: Mon Dec 21: setup and de-risking spike ✅ DONE
- [x] `git init` and create the repo skeleton (§6). Set up a conda env `skylark` with Python 3.11 and a pinned `environment.yml`.
- [x] Install `mujoco`, `mink` or `pinocchio` (IK), `dex-retargeting` (fingertip retargeting, MIT), `stable-baselines3` or `rsl_rl`, `torch`, `imageio[ffmpeg]`, `wandb` (optional).
- [x] **Get assets and confirm they load:**
  - G1 29DoF + Dex3: `unitreerobotics/unitree_mujoco` (`g1_29dof_with_hand`) or `mujoco_menagerie/unitree_g1/g1_with_hands.xml`. Confirm the hand is Dex3-1 and record the commit hash and license (BSD-3).
  - BrainCo Revo2 Touch: official MJCF/URDF + STL. Candidate sources: BrainCo's official download (OpenELAB lists a Touch URDF), the `body-models` project's Revo2 loader (which points to official MJCF + STL), and Unitree's `brainco_hand_service` and `xr_teleoperate` (which has a `brainco` end-effector config; check for hand URDFs and retargeting YAMLs).
  - **Fallback if no Revo2 model is found:** build a Revo2 MJCF from published dimensions and specs with simplified capsule collision. Document it as a deviation.
- [x] Render headless (`MUJOCO_GL=egl`) to confirm video export works on the cluster.
- [x] Decide Track A or B: **Track A, approved by the recruiter (Dec 21).**

### Day 1: Tue Dec 22: embodiments and task environment (covers 1.1 and 1.2) ✅ DONE (started Dec 21)
- [x] **Spec table (1.1)** for Dex3-1 and Revo2 Touch: DoF, joint names, limits, actuation (direct drive vs linkage/coupled), coupling ratios, sensing (33 tactile pads vs fingertip tactile), control mode (position/force hybrid vs position/current), control frequency (from SDK docs; mark unverified values), mass, and fingertip workspace. Pull the numbers from the MJCF files programmatically (`scripts/dump_hand_spec.py`) so the table is reproducible.
- [x] **Hand swap (1.2):** *Done differently: Unitree ships an official G1+Revo2 URDF with the vendor mount transform, so `scripts/build_assets.py` builds both embodiments from official files instead of grafting subtrees.* Original plan: a script that takes the G1 MJCF, removes the Dex3 subtrees at the `*_wrist_yaw_link` (or equivalent) attach frame, and attaches the Revo2 L/R bodies with the correct mounting transform. Update:
  - kinematics (mount offset, palm frame),
  - collision geometry (convex hulls or primitives, with `contype`/`conaffinity` set so the hands and own forearm don't self-collide),
  - inertials (from vendor data, check the total wrist load against the G1 arm),
  - actuators: 6 position actuators per hand with `ctrlrange` = joint limits, `forcerange` from spec, `kp`/`kv` tuned,
  - transmissions: passive distal joints coupled with `<equality joint polycoef>` (or tendons) to match the linkage ratio,
  - sensors: `touch` sensors on fingertip sites (Touch variant), joint position and velocity sensors.
- [x] **Asset validation tests** (`tests/test_assets.py`): the model loads, there's no initial penetration, every joint sweeps its full range without NaN, coupled joints follow their ratio, a gravity hang test is stable, and fingertip workspace point clouds for Dex3 vs Revo2 are saved as a figure. That figure is the first evidence of the morphology gap.
- [x] **Handover environment** `envs/handover.py` (gymnasium API, one class parameterized by `hand={dex3,revo2}`):
  - Scene: fixed-pelvis G1, a table, an object spawned in front of the right hand, and a target zone on the left.
  - Phases (for logging and reward only, not hard-coded motion): `reach_R → grasp_R → lift → transfer (both hands on object) → release_R → carry_L → place_L`.
  - Success: object inside the target zone (±3 cm, upright where relevant), held by the left hand only at release, never touched the table between lift and place, no "teleport" (enforced physically), within T_max = 15 s.
  - Randomization: object type and size, initial xy (±5 cm) and yaw (±30°), mass (×0.5 to 2), friction (0.6 to 1.2), target position.
- [x] **Object set (changed):** *Upright 10 cm objects left no room for two 6–7 cm-wide hands, so objects are 24 cm bars lying across the body, and each hand grasps one end.* Train: `bar` (3×3×24), `plank` (2.4×4.4×24), `rod` (r 1.5, 24), `thick_rod` (r 2, 22). Held-out object: `capsule`. Held-out pose: yaw 35–45° (train ±30°) with the object shifted inward. Configs are in `configs/eval_matrix.yaml`.
- [x] **Grasp feasibility (added):** both hands can lift the bar, but with different grasps and palm heights. See `results/analysis/grasp_feasibility.md` and `results/analysis/fingertip_workspace.png`, which also give a testable Stage B prediction.

### Day 2: Wed Dec 23: Stage 0 source policy and Stage A ✅ DONE (Dec 21)
- [x] **Scripted Dex3 expert** (privileged, uses object pose): wrist waypoint planner + G1 arm IK (mink), with grasps chosen from a small per-object grasp library. Hand closure is driven by a **Dex3 grasp synergy** fitted by PCA on hand joint states from Unitree's public `G1_Dex3_*` LeRobot datasets (record dataset name, revision, and license). Generate about 500–1000 successful randomized episodes in parallel on 64 cores.
  - *Done differently:* the arm is driven by palm-pose deltas through damped IK, and hand closure uses an aperture-grasp chain (`configs/grasp_postures.json`) instead of a PCA synergy from Unitree data (see the Day 2 progress log). 1000 episodes.
- [x] **Source policy π_src:** an MLP (3×512, about 1 M parameters). Observations: 14 arm q/dq, 14 Dex3 q, fingertip positions, object pose and velocity, target, phase one-hot, contact flags. Actions: Δwrist pose L/R (6+6), Dex3 joint targets (7+7). Pretrain with BC plus 2–3 DAgger rounds so it is closed-loop robust. Optionally add a short PPO polish on Dex3.
  - *Done:* BC + intervention DAgger; arm joint state masked; 137-D observation, 26-D action (model card `checkpoints/dex3_source_v3.md`). No PPO polish.
- [x] **Freeze and release** `checkpoints/dex3_source_v3.pt` (v1, v2 superseded) with its config, data hash, and git commit. This is the "named checkpoint" from now on.
- [x] **Stage A evaluation** (`scripts/eval_policy.py`, `results/eval/stageA.json`): 4 train objects + held-out, × 3 configurations, × 50 trials. This is the upper bound and reference.

### Day 3: Thu Dec 24: retargeting layer, Stage B, and why it fails (covers 1.3 and 1.4) ✅ DONE (Dec 22)
- [x] **Correspondence definition (1.3)**, written as `configs/correspondence.yaml` and as a table in the report:
  - **Wrist and palm:** fixed transform T_palm_dex3→palm_revo2 so the *grasp frame* (palm center plus approach axis), not the flange, is preserved. The policy's wrist target goes through this offset, then into G1 arm IK.
  - **Fingertips:** Dex3 thumb ↔ Revo2 thumb, Dex3 index ↔ Revo2 index, Dex3 middle ↔ Revo2 middle. Revo2 ring and pinky have no counterpart, so two variants are compared: (i) they follow the middle finger, or (ii) they stay tucked.
  - **Joints:** fingertip-position optimization (`dex-retargeting` vector/position mode, with weights on thumb–finger vectors) that solves for the 6 active Revo2 joints under limits and coupling. Also a naive baseline: a joint-name and normalized-range linear map. Comparing the two is part of the failure analysis.
  - **Contacts:** map Dex3 pad regions to Revo2 fingertip and palm regions so contact flags in observations keep their meaning.
  - **Observations (inverse map):** Revo2 joint state → nearest Dex3 joint configuration (precomputed lookup or a small fitted regressor), so π_src sees in-distribution inputs. Tactile maps to binary per-finger contact.
  - **Actions:** the forward map above, applied at 50 Hz with rate limiting.
- [x] **Stage B evaluation:** same matrix as Stage A, with retargeting only and **no fine-tuning**. Run both the naive and the optimization retargeters.
- [x] **Failure analysis (the key graded insight).** Classify every failed episode automatically from logged phase, contact, and force data:
  `F1 approach/IK infeasible` · `F2 grasp miss (no stable contact)` · `F3 slip during lift` · `F4 handover collision (5-finger hands collide)` · `F5 left-hand failed to acquire` · `F6 right-hand failed to release` · `F7 drop during carry` · `F8 placement error` · `F9 joint-limit saturation` · `F10 timeout`.
  Pair the counts with mechanistic explanations: the thumb has only 2 active DoF so opposition differs, coupled finger flexion means the policy cannot set distal joints independently, the larger hand collides at the transfer pose, the fingertip workspace is offset, tactile sensing is sparser, and so on.

### Day 4: Fri Dec 25: Stage C fine-tuning (covers 1.5) ✅ DONE (Dec 22, see progress log)
- [x] **What is updated, stated exactly:** *final version in `docs/FINDINGS.md` §12: one PPO residual module (2×256 actor and critic), bounded and added to the retargeted source action; source, retargeting, IK and controllers frozen. No synergy offset; no trunk/LoRA ablation.*
  - *Frozen:* the entire π_src trunk and action head, the observation normalizer, the retargeting geometry, and the arm IK.
  - *Trained:* (1) a **residual adapter** MLP (2×256, last layer zero-initialized) that takes [obs, a_src] and outputs a residual on the 6-D Revo2 hand command per hand plus a small wrist-pose residual (clipped to ±2 cm / ±10°), and (2) optionally a learned **per-hand synergy offset** (12 parameters).
  - Optional ablation: unfreezing only the last trunk layer (or adding LoRA to it) vs adapter-only.
- [x] **Algorithm:** PPO on the residual (rsl_rl or SB3), 48–60 parallel MuJoCo envs on CPU, with the value network on GPU. Reward = phase-progress + success bonus − λ‖residual‖² − penalties (drops, joint-limit hits, excessive contact force, table collisions, hand–hand collision). Add a KL/BC term toward the Stage B action early on so the policy stays close to the source.
  - *Done:* SB3 PPO, 36–48 CPU envs (no GPU: the GPUs are in use by another job). Reward = phase progress + success − residual cost − drop penalty. No KL/BC term; the residual is bounded and zero-initialised instead. Teacher-based residuals were tried first and kept as comparisons.
- [x] Use a **training distribution that excludes the held-out object and pose.**
- [x] Budget: about 5–20 M env steps (10 M pre-registered; cost table in `results/stageC_summary.md`). **Log adaptation cost (M5):** env steps, episodes, wall-clock, GPU-hours, and **0 real or teleop samples**. Also plot a learning curve of success vs samples. That curve is the "low-data" evidence.
- [x] Run with 3 seeds (done Dec 22).

### Day 5: Sat Dec 26: full evaluation, videos, plots (covers 1.6) ✅ DONE (Dec 22)
- [x] **Evaluation matrix** (at least 3 meaningfully different configurations, as required):

  | Config | Variation |
  |---|---|
  | C1 nominal | train objects, nominal poses, nominal physics |
  | C2 pose shift | ±5 cm / ±30° pose plus different target locations |
  | C3 physics shift | mass ×0.5–2, friction 0.5–1.3, actuator gain ±20% |
  | C4 held-out object | unseen object geometry |
  | C5 held-out pose | yaw outside the training range |

  Stages A, B-naive, B-opt, and C × C1–C5 × 50 trials × 3 seeds, with fixed eval seeds that are shared across stages.
  - *Done:* every stage on C1–C5 × 50 trials × 3 evaluation seeds; Stage C also over 3 training seeds. B-naive and B-opt are in `results/eval/stageB_*.json` (0%).
- [x] **Metrics** (logged by `scripts/eval_policy.py`, tabulated by `scripts/make_results.py` → `results/RESULTS.md`):
  - M1 task success, plus per-phase success (grasp, transfer, place), each with 95% Wilson confidence intervals.
  - M2 fingertip tracking error (retargeted target vs achieved, mm) and wrist pose error (mm / deg).
  - M3 drops, unintended contacts (hand–hand, hand–table, self), peak contact force > threshold, joint-limit violations per episode. The base is fixed, so falls N/A; state this.
  - M4 completion time and achieved control frequency (policy Hz, sim real-time factor, inference latency).
  - M5 adaptation cost, as above.
  - M6 failure-category histograms per stage.
- [x] **Videos:** one labeled MP4 per (stage × config), with an overlay reading "Stage B – retarget only – C4 held-out mug – seed 3". Include one success and one representative failure each, plus a stitched montage.
  - *Done differently:* each MP4 shows the stages side by side on the same evaluation seed (2 episodes per configuration, not hand-picked), so successes and failures appear as they occur. No separate montage.
- [x] **Plots:** success by stage × config (grouped bars with CIs), failure-mode stacked bars, the training curve, tracking-error boxplots, and the fingertip workspace overlay.

### Day 6: Sun Dec 27: write-up, reproducibility, submit ✅ DONE (Dec 23) except submission
- [x] **Technical report** (`report/REPORT.md` → `report/REPORT.pdf`, 5 pages; `make report`): source checkpoint card (embodiment, obs/action spaces, 50 Hz, task distribution); spec table; correspondence table; a "retained / frozen / retargeted / replaced / fine-tuned" table; results table; failure analysis explaining why B fails and what C fixed; limitations and deviations.
- [x] **Architecture diagram**: `report/architecture.png`, drawn by `scripts/make_architecture.py` (reproducible, not a hand export).
- [x] **Sim-to-real deployment plan** (`report/SIM2REAL.md`; risks ranked by the measured stress tests):
  - *Calibration:* hand zero offsets and coupling ratios, Revo2 mount-transform measurement, tactile thresholds, camera/mocap for object pose.
  - *Control rate:* 50 Hz policy, hand command bus (RS485/CAN FD via `brainco_hand_service` → DDS), arm via `unitree_sdk2` low-level at 500 Hz.
  - *Latency:* measure end-to-end, then add latency/actuator delay randomization in sim to match.
  - *Safety limits:* joint, velocity, and torque clamps, contact force cap via tactile, e-stop, workspace box, residual magnitude clamp.
  - *Staged validation:* (1) hand-only on the bench, replaying retargeted trajectories; (2) G1 arms in the air with no object; (3) single-hand grasp; (4) handover with a soft object; (5) full eval set. Each stage has go/no-go metrics.
- [x] **Reproducibility check** (done with the existing env, not a new one; episodes identical to the committed files): run a fresh clone in a fresh conda env, `make eval-A eval-B eval-C` reproduces the table from released checkpoints. Pin all external repos (commit hashes) in `THIRD_PARTY.md` with licenses.
- [x] Complete the submission checklist from the PDF (§7).
- [ ] Submit (the candidate).
- [ ] *(Bonus, only if 2+ hours remain)* Assignment 2 pipeline write-up, 2 pages, design only (§8).

---

## 4. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| No usable official Revo2 MJCF/URDF | ~~Medium~~ **Resolved Dec 21** (official Unitree URDF) | Day-0 spike. Fallback is a simplified MJCF from spec sheets, flagged as a deviation. Check `xr_teleoperate`'s BrainCo assets first. |
| Reviewers object to a self-built Dex3 source | Resolved | The recruiter approved a self-trained Dex3 source model (Dec 21). Still released versioned and frozen, with the deviation stated openly (DEVIATIONS D1). |
| Handover RL doesn't converge in time | Medium | The residual is small and zero-initialized with a KL anchor, so Stage C starts from Stage B performance. Use dense phase rewards. Fallback: residual BC from a Revo2 scripted expert (this is still fine-tuning; report it honestly). |
| Contact instability (hands interpenetrating, jitter) | Medium | Use primitive collision geometry, `noslip`/`elliptic` cones, 2 ms timestep, tuned `solref`/`solimp`. Validate on Day 1. |
| Stage A itself is weak | Low–Med | DAgger. Stage A only has to be a clear reference, not perfect. |
| Cluster or headless rendering issues | Low | `MUJOCO_GL=egl`, tested on Day 0. |
| Time overrun | High | Hard cut: Day 5 evening stops new features. Videos and the report outrank extra ablations. |

---

## 5. Explicit "retained / frozen / retargeted / replaced / fine-tuned" (report table skeleton)

| Component | Status |
|---|---|
| G1 body, arms, IK, PD gains | Retained |
| Dex3 hand model | **Replaced** by Revo2 Touch MJCF (kinematics, collision, inertia, actuators, couplings, sensors) |
| π_src trunk + head | **Frozen** |
| Observation normalizer | Frozen. Revo2 observations go through the inverse retarget map |
| Wrist targets | **Retargeted** (palm-frame offset) |
| Finger commands | **Retargeted** (fingertip optimization, 7 → 6 actuators per hand) |
| Residual adapter (+ optional synergy offset) | **Fine-tuned** (PPO in sim, 0 real samples) |

---

## 6. Repository layout

```
skylark-g1-revo2/
├── README.md               # assigned task, quickstart, results table, video links
├── environment.yml         # pinned; Makefile targets for every stage
├── Makefile                # setup / assets / stage0 / eval-A / eval-B / train-C / eval-C / videos / report
├── THIRD_PARTY.md          # every external repo: URL, commit, license, modifications
├── assets/                 # build scripts + generated MJCF (g1_dex3.xml, g1_revo2.xml)
├── configs/                # env, correspondence.yaml, train_*.yaml, eval_matrix.yaml
├── envs/handover.py
├── retarget/               # wrist.py, hand_opt.py, hand_naive.py, obs_inverse.py
├── policies/               # source_mlp.py, residual_adapter.py
├── scripts/                # dump_hand_spec.py, gen_demos.py, train_bc.py, train_residual.py, eval.py, render.py
├── eval/                   # metrics.py, failure_classifier.py, plots.py
├── checkpoints/            # dex3_source_v3.pt, revo2_residual_v1.pt (or HF/Drive link)
├── results/                # CSVs, plots, videos/
├── tests/                  # test_assets.py, test_retarget.py, test_env.py
└── report/                 # REPORT.md/pdf, SIM2REAL.md, architecture.png
```

---

## 7. Submission checklist (from PDF §03), mapped to this plan
- [x] Repo access works and the README names the assignment (public: github.com/chrisantuseze/skylark_labs_takehome)
- [x] Environment reproducible: `environment.yml` + `requirements.lock.txt` + Makefile + clean-clone test
- [x] Source checkpoint and all external repos versioned and licensed: `THIRD_PARTY.md`, model cards
- [x] Baseline / retarget-only / fine-tuned clearly separated: Stages A/B/C in table, plots, videos
- [x] Every test configuration (C1–C12) has labeled videos and a quantitative row
- [x] Architecture, training configs, checkpoints, eval scripts, failure analysis included
- [x] Limitations and deviations stated explicitly (`DEVIATIONS.md`, report §7)

---

## 8. Assignment 2 (bonus) outline, if time permits
New task: e.g. bimanual box lift-and-place while standing, or a tactile-guided drawer open. Pipeline: SONIC whole-body controller (frozen, lower body/balance) + GR00T N1.6/1.7 VLA fine-tuned on a new `G1_REVO2` embodiment (new state/action projectors trained, VLM frozen, DiT action head with LoRA). Synthetic data via GR00T-Mimic/MimicGen-style augmentation from about 20 teleop seeds (xr_teleoperate, `brainco` end-effector), plus Isaac Lab domain randomization (Cosmos for visual augmentation). Minimum real data: about 50–100 teleop episodes for co-training. Sim-to-real: actuator-network/latency randomization, tactile thresholds, the staged rollout from §3 Day 6.

---

## 9. First steps (Day 0) ✅ DONE
- [x] Create the conda env and repo skeleton.
- [x] Fetch the G1+Dex3 MJCF and locate the official Revo2 Touch model (both official Unitree models found).
- [x] Email the recruiter about the source-checkpoint question: done Dec 21; go-ahead given to train our own Dex3 source model.
- [x] Load both hands in MuJoCo, render a frame headless, and dump the spec tables.
