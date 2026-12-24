# Transferring a Dex3-1 bimanual handover policy to BrainCo Revo2 Touch hands

Skylark Labs take-home, Assignment 1. Unitree G1_29DoF (fixed base) in MuJoCo.
Repository: <https://github.com/chrisantuseze/skylark_labs_takehome>

## Summary

A Dex3-1 handover policy is moved to BrainCo Revo2 Touch hands without changing any of its weights. Stage B
adds a fixed retargeting layer between the policy and the new hands. Stage C adds one small residual network,
trained with PPO in simulation, that corrects the retargeted commands. No real or teleoperated data is used.

| Task success (%) | C1–C5 mean | held-out object (C4) | held-out pose (C5) | 7 more held-out configs (C6–C12) |
|------------------------|---------|---------|---------|------------|
| A: Dex3 source policy on Dex3 hands | 97.7 | 100 | 93.3 | 85.6 |
| B: same policy on Revo2, retargeting only | 34.1 | 73.3 | 18.7 | 17.8 |
| C: B + residual, 3 training seeds pooled | 93.7 | 100 | 72.9 | 78.1 |
| C: released checkpoint (seed 0) | 97.1 | 100 | 89.3 | 86.9 |

Retargeting alone fails because the policy's closed-loop cues (how the hand looks when a grasp is complete, how
the object sits in the hand) do not transfer, not because fingertips are placed inaccurately (§4). The residual
recovers the task, and it depends on the source: the same training without the source policy reaches 0% (§5).
The main weakness is the held-out pose, where results vary with the training seed (59–89%).

## 1. Task, source policy and evaluation

**Task.** The right hand picks a bar up from a stand and lifts it, hands it to the left hand, releases it, and
the left hand places it on a target stand. Success means the object rests on the target, level and still, after
a real two-hand handover. The policy runs at 50 Hz; physics runs at 500 Hz.

**Source policy.** No public Dex3 bimanual handover checkpoint exists, so the source was trained in this
repository and frozen before any Revo2 work. From then on it is treated as a released, versioned model.
It is a plain MLP because the input is a low-dimensional state vector and the demonstrations come from one
deterministic expert, so a regression head loses nothing. DAgger handles compounding error, which removes the
usual reason for action chunking. A single small network is also easy to freeze and to describe exactly (item
1.5), and it runs in about 0.5 ms per step on one CPU core. A source trained on human teleoperation would call
for a flow or diffusion chunk head instead.

| | `dex3_source_v3` |
|-------|---------------------------|
| Embodiment | Unitree G1_29DoF, fixed base, Dex3-1 hands (7 joints each) |
| Observation (137-D) | arm and hand joints, palm poses, fingertips and touch, object pose and size, target, task phase |
| Action (26-D) | per hand: palm position and rotation increments (6) and 7 finger targets |
| Control rate | 50 Hz |
| Task distribution | 4 training objects (bar, plank, two rods); object position ±5 cm, yaw ±30°; mass, friction and actuator-gain randomisation |
| Training | MLP 3 × 512; behaviour cloning from a scripted expert plus DAgger; 427 k state–action pairs |
| Release | `checkpoints/dex3_source_v3.pt` (sha256 `8d574a31…`), commit `83a19cd`, model card alongside |

**Evaluation.** Every stage runs on the same configurations and seeds: 3 seeds × 50 trials, so 150 episodes per
configuration (450 for the pooled Stage C). Intervals in `results/RESULTS.md` are 95% Wilson. Stage C choices
were made on a separate validation set (`configs/validation.yaml`), never on these configurations.

| | Configuration | Change from the training distribution |
|---|--------|-------------------------|
| C1 | nominal | none: training objects at the nominal pose |
| C2 | pose shift | object position ±5 cm, yaw ±30°, target ±4 cm |
| C3 | physics shift | mass ×0.5–2, friction 0.5–1.3, actuator gain ×0.8–1.2 |
| C4 | held-out object | a capsule, never seen in training |
| C5 | held-out pose | object beyond the training box (x 0.39 m against 0.27–0.37 m), yaw −30° to −35° |
| C6–C8 | held-out objects | ellipsoid, thin rod (1 cm radius), tall plank |
| C9–C12 | held-out poses | object 3 cm beyond each face of the training box (near, far, outer, inner) |

C6–C12 were added after C1–C5 to test generalisation more broadly. They were defined by fixed rules before any
policy was run on them.

## 2. System architecture

![System architecture. The inner loop is the 50 Hz control loop; the dashed frame is the evaluation loop.](architecture.png){width=100%}

At each 20 ms step the simulator produces an observation. In Stages B and C the retargeting layer converts it
into the observation a Dex3 hand would produce, the frozen source policy outputs a Dex3 action, and the
retargeting layer converts that into Revo2 palm and finger targets. In Stage C the residual adds a bounded
correction. The controllers (arm IK and joint PD, hand joint PD) turn the targets into torques, the simulator
advances, and the next observation closes the loop. Stage A runs the same loop on Dex3 hands, with no
retargeting. Around it, the evaluation loop resets the scene for each test episode and logs the metrics.

## 3. What is retained, frozen, retargeted, replaced and fine-tuned

| Component | Status | Detail |
|---------|-----|-------------------------|
| G1 body, arm kinematics, arm IK and PD gains, 50 Hz action interface | retained | identical in all stages |
| Hands | replaced | Dex3-1 → Revo2 Touch from the official Unitree URDF, on the same wrist link. Coupled distal joints become equality constraints; 6 PD position actuators per hand with URDF torque limits; 5 fingertip touch sensors; URDF inertia and collision geometry, with contact fixes where hulls interpenetrate (`results/analysis/hand_spec.md`) |
| Source policy | frozen | all 612,378 parameters (4 linear layers, 3 LayerNorms) and its observation normalisation; byte-identical to Stage A |
| Observations, Revo2 → Dex3 | retargeted (fixed map) | Revo2 finger joints mapped onto the Dex3 grasp posture; while holding, the policy sees the Dex3 holding posture and a palm pose re-expressed in the Dex3 grasp frame; touch: middle ← max(middle, ring, pinky) |
| Actions, Dex3 → Revo2 | retargeted (fixed map) | palm targets applied through the grasp frame; 7 Dex3 finger targets → 6 Revo2 actuators along a grasp-aperture synergy |
| Grasp-frame calibration | computed once | from 40 Dex3 source rollouts in simulation; no Revo2 data |
| Residual policy | trained (new) | actor `policy_net.0` 185→256, `policy_net.2` 256→256, `action_net` 256→24: **119,576 parameters**. A critic (113,665) and an exploration-noise vector (24) are used only during training |

Nothing else is updated: no adapter is inserted into the source network, no head is replaced, and the
controllers are not tuned. The full correspondence (joints, fingertips, palm and wrist, contacts, observations,
actions) is in `configs/correspondence.yaml`.

## 4. Stage B: why retargeting alone fails, and what fixes it

Each retargeting variant was evaluated on all 750 test episodes, and its failures were traced to a mechanism.

| Retargeting variant | Success | Why it fails |
|---------|--|--------------------------|
| Joint-name linear map | 0% | The open Revo2 thumb looks to the policy like a Dex3 thumb at both joint limits, a state it never saw. It closes the hand before reaching the bar. |
| Fingertip least squares | 0% | Matching Dex3 fingertip positions keeps the smaller Revo2 hand half-closed during the reach, so the policy stops 11 cm short. This variant had the lowest fingertip error (16 mm). |
| Grasp-synergy chain map | 0% | Grasps transfer (85% hold the bar), but the Revo2 fingers stop on the bar before the Dex3 "grasp complete" posture is reached, so the policy never lifts. |
| + report a closed Dex3 hand while holding | 0% | The lift starts, but the Revo2 thumb twists the bar 30–55° in the hand. The policy reads this as a bad grasp and puts the bar back. |
| + grasp frame (final Stage B) | 34% | While holding, the policy sees and steers a virtual Dex3 palm placed where a Dex3 hand would hold this object, so its cues match what it learned on Dex3. |

Fingertip accuracy is the wrong objective. The source policy acts on its own closed-loop cues, and retargeting
has to reproduce those. The remaining Stage B failures are dynamic: slips during the lift (192 of 494 failures),
reach failures where the rotated Revo2 thumb meets the stand (111), and placement errors (103). A static map
cannot correct grip force or contact geometry, so these are what Stage C has to learn.

The grasp-frame design came from inspecting failed C1/C2 episodes. No number was tuned on them, but the design
did see them. Every later choice used the validation set.

## 5. Stage C: residual fine-tuning

**Method.** A residual policy reads the Dex3-frame observation, the source action, and the Revo2 finger joints
and touch. Its output is scaled (palm ×0.3, fingers ×0.5 of the command range), added to the retargeted action,
and clipped. The output layer starts at zero, so training starts exactly at Stage B. It is trained with PPO on
the training distribution only. The reward is task-phase progress, minus 5 for a drop, minus a small cost on
the correction size (0.005·‖r‖²). The recipe and the 10 M-step budget were fixed before training, and the final
checkpoint is used.

The same recipe was run with three seeds to measure its spread. Seed 0 is the released checkpoint: it was the
first run, and it was named the export before any test result existed.

![Stage C training: success of the training rollouts, with Stage B and the scripted Revo2 controller as references.](../results/plots/stageC_ppo_curve.png){width=70%}

**Adaptation cost (M5).** One run: 10 M simulated steps (72 k episodes), 2.0 h on CPU with 36 parallel
environments. No demonstrations, no real or teleoperated samples.

**Is this transfer, or a new policy?**

| Control | C1–C5 success |
|--------------------------|--------|
| Released residual (seed 0) with the source action set to zero | 0% |
| PPO from scratch: same reward, network size, inputs and 10 M steps, no source | 0% |
| Behaviour cloning from the scripted Revo2 controller | 70.9% (C5: 15%) |
| The scripted Revo2 controller itself | 87.3% |

Without the source policy, neither the trained residual nor PPO from scratch completes a single episode.

**How much of the source is preserved.** All source parameters are unchanged. In behaviour, the correction is
40% of the executed action magnitude, mostly in palm motion (87% of the palm command against 27% of the finger
command). Much of it removes waiting time the source learned from its scripted teacher: completion takes 1.7 s
against 5.9 s for Stage A. A 6× larger correction cost lowers the share to 30% and keeps C1–C4 at 99–100%, but
C5 falls to 5%. On these hands, staying closer to the source costs generalisation.

**Side experiment, not used in the released system.** Averaging the three seeds' corrections, or distilling
that average into one network, raises C5 to 97–98%. It also lowers the thin-rod score to 29–39% (seed 0: 100%)
and adds two stages to the pipeline. Details are in `docs/FINDINGS.md` §13–16.

## 6. Results

All required metrics, pooled over C1–C5. `results/RESULTS.md` has per-configuration values and intervals.

| Metric | A: source on Dex3 | B: retarget only | C: 3 seeds pooled | C: seed 0 |
|-----------|-------|-------|-------|-------|
| **M1** task success (%) | 97.7 | 34.1 | 93.7 | 97.1 |
| grasp / handover success (%) | 99.6 / 97.7 | 80.1 / 49.6 | 99.1 / 94.9 | 98.9 / 97.6 |
| **M2** fingertip / wrist tracking error (mm) | 16 / 8 | 21 / 10 | 34 / 15 | 32 / 15 |
| **M3** object drops (% of episodes) | 2.1 | 32.5 | 4.8 | 1.5 |
| hand–table / hand–hand contact (%) | 7.3 / 0.0 | 40.5 / 2.7 | 2.8 / 0.2 | 2.1 / 0.4 |
| excess contact force, > 15 N (%) | 0.4 | 15.7 | 8.0 | 0.7 |
| joint-limit violations (%) | 0 | 0.1 | 0 | 0 |
| **M4** median completion time (s) | 5.9 | 3.7 | 1.9 | 1.7 |
| policy inference per step (ms; budget 20 ms) | 0.5 | 2.0 | 2.9 | 2.9 |
| **M5** adaptation data | n/a | 40 Dex3 sim rollouts, no training | 3 × 10 M sim steps | 10 M sim steps, 2.0 h |
| real or teleoperation samples | 0 | 0 | 0 | 0 |
| **M6** failed episodes (main modes) | 17 / 750 (slip at lift, carry drop) | 494 / 750 (slip at lift, reach) | 141 / 2250 (slip at lift, carry drop) | 22 / 750 (slip at lift) |

Tracking error is measured against each stage's own commanded targets. Stage C's residual moves away from the
retargeted targets on purpose, so its error is larger by construction. The base is fixed, so falls do not
apply; M3 is covered by drops, unintended contacts, contact force and joint limits.

![Task success by stage and configuration, with 95% intervals. "B before" is the joint-name retargeting.](../results/plots/success_by_stage.png){width=100%}

![Task success on the extended held-out set. Grey bars: the scripted Revo2 controller, for reference.](../results/plots/heldout_extended.png){width=100%}

On the extended set Stage C is close to the source on average (78.1% against 85.6%). It beats the source at
the far pose (68% against 54%) and is worse at the near pose (42% against 77%). The scripted Revo2 controller
also reaches only 47% at the near pose, so the Revo2 hand itself reaches that position poorly. The thin rod
depends on the training seed (41–100%).

![Failure modes as a share of all C1–C5 episodes.](../results/plots/failure_modes.png){width=85%}

**Videos.** `results/videos/stages/` shows Stages A, B and C side by side, three episodes for each of C1–C12,
labelled with stage, configuration, seed and outcome. The episodes are the first evaluation seeds, not picked by
outcome, so failures are included. `results/videos/before_after/` shows Stage B before and after the grasp-frame
fix.

## 7. Sim-to-real deployment plan

Nothing has been run on hardware. The plan is ordered by what the simulated stress tests showed to matter
(`results/ROBUSTNESS.md`; the full plan is `report/SIM2REAL.md`).

| Stress test, mean of C1, C2, C5 (%) | none | +20 ms latency | +40 ms latency | 5 mm pose noise | 1 cm pose bias |
|---|---|---|---|---|---|
| A: source on Dex3 | 97 | 92 | 9 | 96 | 74 |
| C: seed 0 | 95 | 92 | 72 | 91 | 81 |

**Calibration.**

- Revo2 finger zero and range against the encoders (< 2° error).
- Hand mount on the wrist link (< 2 mm, < 1°); this transform defines the grasp frame.
- Camera-to-base extrinsics for the object pose (bias < 5 mm, since a 1 cm bias costs 14 points).
- A map from real touch readings to the simulated touch range.
- Arm reach checks to fixed targets (< 5 mm).

**Control rate and latency.** The policy runs at 50 Hz with 2.9 ms of compute. Arm targets go through IK to the
G1 joint PD loop over DDS, and the Revo2 hands run a 100 Hz serial-to-DDS loop (`brainco_hand_service`).
End-to-end latency is measured first. Up to 20 ms, deploy as is. Between 20 and 40 ms, retrain only the residual
with the measured delays. Above 40 ms, reduce perception latency first, because the source policy itself fails
at 40 ms.

**Safety limits, enforced outside the network.**

- Palm motion ≤ 1 cm and 0.08 rad per step; the residual is bounded by construction.
- Joint position, velocity and torque clamps at 90% of the URDF limits.
- Palm targets clipped to the table workspace; objects placed only inside the validated region.
- Fingers open if the estimated grip force stays above 15 N for 100 ms.
- Hold position and open the hands on stale inputs (> 40 ms) or unexpected contact.
- A hardware e-stop and a torque-limited arm mode in every stage.

**Staged hardware validation.** Each stage has a fixed number of trials and a go / no-go gate.

| Stage | Setup | Go | Stop |
|-|----------|----------|--------|
| 1 | hands on the bench, replaying simulated finger trajectories | finger tracking within 1.5× of simulation; latency measured | offset > 5 mm after calibration |
| 2 | arms in the air, full policy on a static recorded object pose | palm paths within 1 cm of simulation | any clamp or watchdog trigger |
| 3 | right-hand grasp and lift, training objects | ≥ 90% grasp in 20 trials, no force-cap event | > 20% drops |
| 4 | full handover with a foam bar | ≥ 80% success in 20 trials | any unintended collision |
| 5 | training objects at C1/C2 poses, then a held-out object and pose | M1–M6 reported as in simulation | — |

The source network and the retargeting stay frozen on hardware. If a gate fails, the simulation is refitted to
the bench measurements and only the residual is retrained.

## 8. Limitations

- **Self-trained source policy.** It was frozen and versioned before any transfer work, but it is not a
  third-party checkpoint.
- **Seed sensitivity out of distribution.** C5 ranges 59–89% across three training seeds, and the thin rod
  41–100%. C1–C4 are 95–100% for every seed.
- **Near poses** are weak for every Revo2 policy tested, including the scripted controller.
- **Privileged object state.** The policies read the true object pose; hardware needs a perception system.
- **Hand model.** The Revo2 PD gains are chosen, not identified, and the touch model is idealised.
- **Fixed base, CPU-only training.** Both are allowed by the assignment; balance is not tested.

Deviations from the assignment and every design decision, including rejected candidates, are listed in
`DEVIATIONS.md`.

## 9. Reproducing the results

```bash
make setup && conda activate skylark   # pinned environment
make assets test                       # upstream repos, MJCF models, tests
make eval-A eval-B eval-C              # C1-C5 per stage (QUICK=1: 5 trials)
make eval-ext results                  # C6-C12, tables and plots
make train-C                           # retrain Stage C (about 2 h, CPU)
```

| Deliverable | Location |
|---------|-----------------|
| Source policy and model card | `checkpoints/dex3_source_v3.pt`, `checkpoints/dex3_source_v3.md` |
| Released Stage C checkpoint and model card | `checkpoints/revo2_gf_ppo_s0/` |
| Evaluation configurations | `configs/eval_matrix.yaml`, `configs/heldout_extended.yaml`, `configs/validation.yaml` |
| Results, plots, raw episode data | `results/RESULTS.md`, `results/plots/`, `results/eval/` |
| Videos | `results/videos/` |
| Upstream repositories, versions, licences, modifications | `THIRD_PARTY.md` |
| Deviations and design decisions | `DEVIATIONS.md`, `docs/FINDINGS.md` |
