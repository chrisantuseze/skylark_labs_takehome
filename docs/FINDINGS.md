# Major discoveries and fixes

This is the engineering record of the problems that changed the results, in the order we met them. Each entry gives the symptom, how the cause was found, the fix, and the evidence. Numbers are success rates on the evaluation matrix: C1 nominal, C2 pose shift, C3 physics shift, C4 held-out object, C5 held-out pose. Each configuration has 150 episodes unless stated otherwise. Before/after videos are in `results/videos/` (see the last section).

| # | Problem | Stage | Effect of the fix |
|---|---|---|---|
| 1 | The held-out capsule was never released | source (A) | C4 0% → ~100% |
| 2 | Standard DAgger made the student worse | source (A) | training score 0.87 → 0.96 instead of collapsing to 0.13 |
| 3 | Palm rotation target wound up; the arm sank while lifting | env / teacher | teacher C5 72.7 → 96.7%, C4 59.3 → 97.3% |
| 4 | Episodes were not reproducible | env | ±3-point run-to-run noise → identical reruns |
| 5 | The policy keyed its grasp on arm joint angles | source (A) | C5 47 → 93% |
| 6 | The Revo2 grasp postures had no thumb opposition | retargeting | Revo2 teacher ~1% → 100% on C1 |
| 7 | Stage B: the grip-complete cue never arrived on Revo2 | retargeting | reached-lift 16% → 23% (success still 0%) |
| 8 | **Stage B: the Revo2 grip twists the object; the source then "re-grasps"** | retargeting | **Stage B 0% → 24 / 27 / 28 / 73 / 19%** |
| 9 | PPO fine-tuning learned to drop the object on purpose | fine-tuning (C) | removed the reward hack; PPO still 0% (method replaced) |
| 10 | Teacher-trained residuals did not really preserve the source | fine-tuning (C) | measured (palm corrections 1.07–1.25× the commands); replaced |
| 11 | **Residual RL works once Stage B works** | fine-tuning (C) | **Stage C 100 / 95.8 / 100 / 100 / 72.9% (3 seeds), no teacher** |
| 12 | Final Stage C: one PPO run, seed 0 released | fine-tuning (C) | 97.1% on C1–C5 (seed 0); method 93.7% over 3 seeds |
| 13–14 | Side experiment: seed ensemble and distillation | fine-tuning (C) | C5 72.9 → 96.7–98.0%, but thin rod 100 → 29–39%; not deployed (§16) |
| 15 | Extended held-out set: 3 objects, 4 poses | evaluation | Stage C 78.1% vs source 85.6%; weak at the near pose |
| 16 | Back to a single PPO run | fine-tuning (C) | simpler, reproducible pipeline; seed spread reported |

---

## 1. The held-out capsule was never released (C4 0%)

- **Symptom.** `dex3_source_v1` grasped the capsule and carried it to the handover every time, but never opened the right hand (C4 0%).
- **Cause.** With fixed object sizes and no notion of task progress in the observation, the release decision depended on object-specific cues that did not carry over to the capsule's shape.
- **Fix.** Per-episode object-size randomisation, plus the object's half-extents, the task phase (one-hot) and the time in phase in the observation. The scripted teacher also got an observable release trigger. The capsule stays held out. (DEVIATIONS L13, commit aec1bba.)

## 2. Standard DAgger made the student worse

- **Symptom.** Every DAgger variant degraded the student round after round, for example 0.87 → 0.44 → 0.13 on the training distribution. That covered per-step mixing, switch mixing, retraining and warm starts.
- **How found.** We measured how much the teacher's labels disagree with what it actually does. On states the teacher drove itself the disagreement was 0.01–0.05 action units; on student-driven states it was 0.1–0.3. The teacher is a stage machine with timers, so it lags the scene when it is not the one acting, and its labels there are wrong.
- **Dead end.** A memoryless re-implementation of the teacher (`policies/expert_markov.py`) reached only 58–72%: knowing when the grip is complete needs the closing timer.
- **Fix: intervention ("takeover") DAgger.** The student drives for a random 0–7 s, then the teacher takes over and finishes. Only the teacher-driven steps of successful episodes are kept, so every label comes from the teacher acting on its own trajectory while still covering states the student reaches. Training-distribution success: 0.903 → 0.960. (L12, commit 83a19cd.)

## 3. Rotation-target wind-up: the arm sank while lifting

- **Symptom.** At the held-out pose the object dropped during the lift, for the teacher as well as the student.
- **Cause.** When the arm could not reach a commanded palm orientation, the rotation target kept accumulating, reaching 60–100° away from the real palm. The inverse kinematics then traded position for rotation, so the arm sank. The position target already had a 5 cm clamp; the rotation target had none.
- **Fix.** Anti-windup: the commanded orientation is kept within 0.35 rad of the measured palm. The teacher's lift de-rotation is now relative to the measured palm. Teacher C5 72.7 → 96.7%, C4 59.3 → 97.3%. (L14, commit 83a19cd.)

## 4. Non-deterministic episodes

- **Symptom.** Identical evaluation runs differed by up to 3 points.
- **Cause.** `reset()` did not refresh the contact flags, so the first observation carried the previous episode's "holding" flags.
- **Fix.** Refresh the flags at reset, and add a regression test (`tests/test_determinism.py`). All earlier numbers were superseded. (L14.)

## 5. The source policy keyed its grasp on arm joint angles

- **Symptom.** In C5 grasp failures the palm sat at the grasp pose within 1–5 mm and 2–3°, yet the hand never closed.
- **Cause.** The closing decision depended on arm joint angles, which are out of distribution at a held-out pose. The arm actions are Cartesian (the IK handles joints), so the policy does not need them.
- **Fix.** Mask arm joint positions and velocities from the policy input. To keep C5 a true held-out test, this was selected on the training-distribution score (0.960 vs 0.943), not on C5. For the record, C5 went from 47% to 93%. It also makes the source independent of arm state, which retargeting cannot change. (L15, `dex3_source_v3`.)

## 6. The Revo2 grasp postures had no thumb opposition

- **Symptom.** Even the scripted teacher reached only about 1% with the Revo2 hand, so it was unclear whether the Revo2 hand could do the task at all.
- **Cause.** The Day 1 search for Revo2 closing postures started from a single point and settled on a posture with the thumb 9 cm *beside* the fingers rather than opposite them.
- **Fix.** Add a second start with the thumb rotated fully into opposition. The Dex3 postures are unchanged. The Revo2 teacher went to 100 / 92 / 76 / 100 / 69% on C1–C5, which shows the embodiment is capable. (L16–L17, commit 2c602a1.)

## 7. Stage B: the grip-complete cue never arrived on Revo2

- **Symptom.** With the grasp-synergy hand map, the transferred policy approached and closed on the bar (98% touch, 85% hold) and then just kept closing.
- **How found.** We compared the policy's hand commands on Dex3 and on Revo2. On Dex3 the fingers reach the end of the closing chain on the bar (7.8–8.0 of 8), and that is where the policy commits to squeeze and lift. The Revo2 fingers stop on the bar at about 6, so that cue never arrives.
- **Fix (partial).** "Contact-aware" observation map: while the Revo2 hand holds the object, the policy is shown a closed Dex3 hand. Reached-lift rose 16% → 23%, but success stayed 0%. (Commit 2c602a1.)

## 8. Stage B: the Revo2 grip twists the object, and the source policy "re-grasps" (main finding)

- **Symptom.** Stage B stayed at 0% even after fix 7. The episodes looked like drops during the lift.
- **Diagnosis, step by step:**
  - Swapping one control channel for the scripted teacher did not isolate it. Teacher hand with source palm gave 0% (C1 and C2); teacher palm with source hand gave 0% on C1 and 35% on C2 (20 trials each). The two channels are coupled through the closed loop, so the failure had to be found in what the policy observes.
  - Tracing the carry showed that the "drops" were the policy putting the bar back on the stand while still holding it. It lifted 2–5 cm, turned the palm by up to 50°, and lowered again: the behaviour of a policy trying to re-grasp.
  - We compared the policy's inputs on Revo2 with its inputs on Dex3 at the same moment of the task, feature by feature in standard deviations of the Dex3 data. The largest gaps were the object's orientation (up to 58 SD) and the reported hand state (up to 111 SD).
  - Then we measured the object pose relative to the palm. The Revo2 opposed thumb **twists the bar 30–55° inside the grip** as the hand closes, while Dex3 holds it nearly aligned. The source policy steers the carry from the object's orientation, so it saw a badly tilted bar and kept correcting. The Revo2 scripted teacher succeeds only because it ignores object orientation during the carry.
  - Second cause: during the hold, the Dex3 hand posture the policy expects is clearly squeezed (thumb joint 0.50 rad), but fix 7 showed it a closed hand with no squeeze (0.04 rad). Replacing that one input with Dex3 values was what moved the policy's lift command.
- **Dead ends.**
  - Shifting the virtual palm by the measured difference in holding position: the approach got worse (grasps 77 → 25%), because the approach and the hold need different offsets.
  - Reporting a "straightened" object pose: the right hand then carried properly, but the left hand aimed at a bar that wasn't there, so no handover completed.
  - A stronger grip calibration: more grasps, but more drops, so it was rejected.
- **Fix: grasp-frame virtual palm** (`policies/retarget.py`, `grasp_frame=True`). When a hand closes on the object, the layer computes where a Dex3 palm would be if it held this object at Dex3's usual holding pose, and freezes the transform from the real Revo2 palm to that virtual palm. While holding:
  - the source policy sees and steers the virtual palm;
  - the object pose stays true, so the other hand aims at the real bar;
  - the reported hand posture is the measured Dex3 holding posture.

  The usual holding pose and posture come from Dex3 source rollouts on the training distribution (`scripts/calibrate_dex3_hold.py`, giving `configs/dex3_hold_frame.json`). No Revo2 data and no evaluation configurations were used, and nothing is learned.
- **Result (750 episodes, commit 2cd4641):**

  | Stage B variant | C1 | C2 | C3 | C4 | C5 |
  |---|---|---|---|---|---|
  | joint-state chain map (before) | 0 | 0 | 0 | 0 | 0 |
  | + grasp-frame virtual palm (after) | 24.0 | 26.7 | 28.0 | 73.3 | 18.7 |

- **Caveat.** The diagnostics above used 20-trial subsets of C1 and C2. The final setup contains no number tuned on them (the grip calibration tested there was rejected), but the design was examined against those configurations.

## 9. PPO fine-tuning learned to drop the object on purpose

- **Symptom.** In the first PPO run on a residual over the frozen source, drops rose from 21% to 70%.
- **Cause.** The action-rate penalty on exploration noise cost about −4.8 per episode, more than the −2 drop penalty. Ending the episode early by dropping was the cheapest option.
- **Fix.** Remove the action-rate term, raise the drop penalty to −5 and shrink the residual cost. Returns then improved (−2.5 → +1.5) and drops fell to 9%, but within 6.2 M steps no episode got past the lift. The method was replaced by residual DAgger toward the Revo2 scripted teacher. (L18.)

## 10. Teacher-trained residuals did not really preserve the source

- **Observation.** The first Stage C residual (DAgger toward the Revo2 scripted teacher, 3×512 network, allowed to override the full action range, on the `chain_contact` base) reached 79.2% mean. But:
  - zeroing either its palm or its hand half dropped success to about 0%;
  - a Revo2 policy trained from scratch with the same teacher and budget reached 70.9%;
  - measured directly (`scripts/preservation.py`), its palm corrections were **1.25×** the size of the palm commands themselves.

  It was mostly imitating the teacher with the source as an input, which falls short of item 1.5 ("preserve as much of the source policy as practical").
- **Attempts on the fixed (grasp-frame) base, all trained toward the same teacher:**

  | Variant | C1 | C2 | C3 | C4 | C5 | mean | palm correction / palm command |
  |---|---|---|---|---|---|---|---|
  | adapter bounded to ±0.25, 2×256 (3 seeds) | 82.2 | 61.3 | 56.0 | 88.0 | 15.6 | 60.6 | 1.07 |
  | unbounded residual, 3×512 (1 seed) | 100 | 72.7 | 65.3 | 93.3 | 6.7 | 67.6 | — |
  | fingers-only adapter (training distribution, 1 seed) | 3.5–7% vs Stage B 17.5%: worse than no adapter | | | | | | 0 |

- **Why.** The teacher's actions are a different strategy, not a correction of the source. Its finger timing is tied to its own arm motion (see entry 8's channel-swap test), so imitating it pulls the whole behaviour toward the teacher. Bounding the network limits how far it can go, but does not change where it is pulled.

## 11. Stage C: residual RL works once Stage B works

- **Why PPO failed before (entry 9).** It started from a base with 0% success, so the reward never included a success to reinforce.
- **What changed.** On the grasp-frame base, Stage B already succeeds 17.5% of the time on the training distribution. That is the classic residual-RL setting: a zero-initialised, bounded correction on top of the frozen source and retargeting, trained from task reward alone. There is no teacher, so nothing pulls the policy toward another strategy.
  - Bounds: palm motion ±0.3 of the per-step limits; finger commands ±0.5.
  - Penalty on the correction size: 0.005·|r|².
- **Learning curve (training-distribution rollouts, with exploration noise):** 11% at the start → 63% at 0.9 M steps → 78% at 1.4 M → 92.5% at 3.7 M steps.
- **Preservation, and how it changes with training** (`scripts/preservation.py`, 50 episodes over C1–C5; share = mean |correction| / mean |executed action|):

  | Stage C variant | mean success C1–C5 | all dims | palm | fingers |
  |---|---|---|---|---|
  | teacher residual, `chain_contact` base (entry 10) | 79.2 (3 seeds; shares: seed 0) | 0.26 | 1.25 | 0.15 |
  | teacher adapter ±0.25, grasp-frame base | 60.6 (3 seeds; shares: seed 1) | 0.20 | 1.07 | 0.11 |
  | **PPO residual at 2 M steps** (snapshot, seed 0) | 91.5 | **0.18** | **0.38** | 0.13 |
  | **PPO residual at 10 M steps** (final, seed 0) | **97.1** | 0.40 | 0.87 | 0.27 |

  Early in training the RL residual corrects much less than the teacher-trained ones while already outperforming them. With longer training and a small size penalty (0.005·|r|²) the correction grows: success rises from 91.5% to 97.1%, and the corrections roughly double. Parameter-wise the source is preserved completely in every variant (frozen, 100% of its weights). Behaviour-wise the trade-off between fidelity and success is set by training length and the size penalty. Switching the correction off gives exactly Stage B. (The 2 M-step snapshot was an intermediate checkpoint that was later overwritten; its evaluation is kept in `results/eval/stageC_ppo_s0_at2M.json` for the record, and nothing was selected on it.)
- **Final results:** see section 12.

## 12. Final Stage C

PPO residual on the grasp-frame base. 3 seeds at the pre-registered 10 M env steps, final checkpoints, no selection on evaluation configurations (`results/stageC_summary.md`):

| | C1 | C2 | C3 | C4 held-out object | C5 held-out pose | mean |
|---|---|---|---|---|---|---|
| Stage A: Dex3 source | 100 | 97.3 | 98.0 | 100 | 93.3 | 97.7 |
| Stage B: retargeting only (grasp frame) | 24.0 | 26.7 | 28.0 | 73.3 | 18.7 | 34.1 |
| **Stage C: + PPO residual (3 seeds)** | **100** | **95.8** | **100** | **100** | **72.9** | **93.7** |
| per seed, C5 | | | | | 89.3 / 70.7 / 58.7 | |
| Revo2 scripted teacher (reference) | 100 | 92.0 | 76.0 | 100 | 68.7 | 87.3 |
| Revo2 BC from scratch (2 seeds) | 84.3 | 85.3 | 73.3 | 96.7 | 15.0 | 70.9 |

- **Generalisation.**
  - C1–C4 are solved: physics shift is 100% (the teacher reaches 76%), and the held-out capsule is 100%.
  - The held-out pose is the remaining gap: 72.9%, and seed-dependent. Its failures are mostly slips at the lift (F3: 13, 16 and 52 episodes per seed), with some carry drops and placement errors.
- **Cost (M5).**
  - 10 M simulated steps per seed: about 72 k episodes (seed 0) and 2 h on 36 CPU workers.
  - No demonstrations and 0 real or teleop samples.
  - The curve passes the teacher's training-distribution score (78%) at about 1.4 M steps (seed 0) (`results/plots/stageC_ppo_curve.png`).
- **Speed.** Median completion is 1.7 s, against 5.9 s for Stage A and the teacher. The source inherited the scripted teacher's fixed waits, and RL removed them. Peak palm speed is unchanged (0.57 vs 0.50 m/s, 99th percentile) and arm joints stay far below the URDF limits. Contact forces are *lower* (median peak 9 N, against 11 N for Stage A and 15 N for the teacher), with hand–table contact in 2% of episodes and no joint-limit steps.
- **Tracking error is higher** (fingertip ≈ 34 mm, wrist ≈ 14 mm, against ≈ 20 mm and 9 mm in Stage B). Both are measured against the *retargeted* targets, and the residual deliberately moves the commands away from them.
- **Preservation, honestly.**
  - Parameter level: the source is untouched (frozen, 100% of its weights), as are the retargeting and controllers.
  - Behaviour level, at 10 M steps: the correction is 40–56% of the executed action magnitude (palm 0.87–1.11×, fingers 0.27–0.41×). That is as large as or larger than the teacher-trained residuals; much of it is the removed waiting time.
  - The 2 M-step snapshot of seed 0 was much gentler (0.18 overall) at 91.5% success. Training length and the size penalty set this trade-off. A run with a 6× larger penalty (0.03, 1 seed, 10 M steps) lowers the correction share to 0.30 (fingers 0.20, palm 0.96) and scores 100 / 99.3 / 100 / 100% on C1–C4, but **5.3% on C5** (grasp 17%). A smaller correction keeps more of the source behaviour inside the training distribution and loses the held-out pose. So the default penalty stays (pre-registered; not re-selected on test results). Evaluation: `results/eval/stageC_ppo_rc03_s0.json`, `results/preservation/preservation_stageC_ppo_rc03_s0.json`.
- **What is updated (assignment 1.5).** One new module: a residual policy (SB3 PPO; 2×256 MLP actor and critic; input = source observation, source action and the Revo2 hand state, normalised). Its output is bounded and added to the retargeted source action. Frozen: the Dex3 source network, the retargeting layer (including the grasp frame), the IK, and the controllers.
- **Exported checkpoint:** `checkpoints/revo2_gf_ppo_s0/` (`ppo.zip`, `vecnorm.pkl`, `meta.json`; [model card](../checkpoints/revo2_gf_ppo_s0/MODEL_CARD.md)). Seed 0 was chosen because it was the first run, not by score. After a detour through an ensemble and distillation (§13–14), this is again the released Stage C (§16).

## 13. Side experiment (not deployed): 3-seed ensemble, chosen on a separate validation set

**Problem.** The held-out pose (C5) depended on the training seed (89 / 71 / 59%). A reviewer watching a C5 video of one seed could see a failure that another seed does not make.

**Protocol (DEVIATIONS L21).**
- Two validation poses that are not test configurations (`configs/validation.yaml`, seeds 10 and 11): V1 is an inner pose with yaw +30..35°, and V2 is lateral.
- The selection rule was written down before any challenger finished: take the highest mean validation success, and on a tie (within 2 points) keep the candidate with fewer changes.

**Ensemble of the three L20 seeds** (their corrections averaged; nothing retrained):

| | V1 | V2 | C1 | C2 | C3 | C4 | C5 | test mean |
|---|---|---|---|---|---|---|---|---|
| single seeds | 75 / 79 / 70 | 100 / 97 / 100 | 100 | 95.8 | 100 | 100 | 72.9 | 93.7 |
| **ensemble** | **100** | **100** | **100** | **99.3** | **100** | **100** | **96.7** | **99.2** |

- Safety improves as well: excess-force episodes drop from 8.0% to 0.7% (Stage A 0.4%), drops from 4.8% to 0.1%, and hand–table contact is 2.1%.
- Preservation share is 0.39 (palm 0.88, hand 0.27).
- Latency is 2.4 ms per step (p99 2.8 ms) on CPU.

**Challenger rejected (L23).** It used hand-relative inputs plus a contact-force cost (3 seeds, 10 M steps). On validation V1 / V2 the seeds scored 0 / 0, 33 / 95 and 9 / 72%, and their ensemble 68 / 95%. One seed never learned the task. Rejected, and not run on the test set.

**Ablations.** Both show that the source policy, not the new module, carries the task:
- *Source removed at test time* (correction only): 0% on C1–C5.
- *PPO from scratch* (same reward, network, inputs and 10 M steps, full action authority; `checkpoints/experiments/revo2_scratch_ppo_s0`): 0% on C1–C5, and 0% training success throughout. Grasps occur in 2% of episodes or fewer.

**Robustness (`results/ROBUSTNESS.md`).**
- *Pose sweep:*
  - Stage C beats Stage A beyond yaw ±40° (at −50°: 92% against 0%).
  - It is weaker at yaw −40° (50% against 92%) and at x = 0.24 m (29% against 79%). These are stated limitations.
- *Latency:* both Stage A and Stage C degrade at 40 ms (9% and 68% for the ensemble; 78% for the distilled single model, §14). The fragility comes from the source, so the sim-to-real plan includes latency randomisation.
- *Perception:* 5 mm per-step noise has little effect (99%), and a 1 cm constant bias costs 5 points (94%; Stage A 74%).

## 14. Side experiment (not deployed): the ensemble distilled into a single model

**Why.** An ensemble of three policies is harder to deploy, explain and audit than one network, and its inference takes 3.6 ms instead of 2.5 ms.

**Method (DEVIATIONS L25; `scripts/distill_residual.py`).**
- One residual network with the same architecture and observation normalisation as seed 0, initialised from seed 0.
- It is trained to reproduce the ensemble's averaged correction, weighted by each output's command scale.
- Training is DAgger-style: 8 rounds of 1,000 episodes (about 860 k labelled steps). In round 0 the ensemble drives; from round 2 on, the student drives.
- Training distribution only, on seeds disjoint from evaluation and validation.
- About 14 min on 40 CPU workers. No new reward, no RL, no demonstrations.

**Selection rule, written down before the run.** Use the final round, with no choosing between rounds. Deploy it if its validation success is within 2 points of the ensemble's. Validation V1 / V2: **100 / 100%** (ensemble 100 / 100%), so it was deployed.

| | C1 | C2 | C3 | C4 | C5 | mean | excess-force episodes | drops | preservation share | inference |
|---|---|---|---|---|---|---|---|---|---|---|
| ensemble (3 networks) | 100 | 99.3 | 100 | 100 | 96.7 | 99.2 | 0.7% | 0.1% | 0.39 | 3.6 ms |
| **distilled (1 network)** | **100** | **98.7** | **100** | **100** | **98.0** | **99.3** | **0.5%** | **0.1%** | **0.40** | **2.5 ms** |

Stress tests: +40 ms latency 78% (ensemble 68%), 1 cm perception bias 95%. The sweep matches the ensemble within a few points (`results/ROBUSTNESS.md`).

**What is updated (assignment 1.5), unchanged from before.** One new module, now a single 2×256 MLP residual policy: `checkpoints/experiments/revo2_gf_ppo_distilled/`. The Dex3 source, the retargeting, the IK and the controllers stay frozen.

## 15. Extended held-out set: three more objects, four more poses

`configs/heldout_extended.yaml` (DEVIATIONS L24): seven test configurations, defined by fixed rules before any policy was scored on them. Adding the objects leaves earlier episodes unchanged (60 of 60 identical for Stages A and C). 150 episodes per cell; `results/plots/heldout_extended.png`.

| | C6 ellipsoid | C7 thin rod | C8 tall plank | C9 near | C10 far | C11 outer | C12 inner | mean |
|---|---|---|---|---|---|---|---|---|
| A: Dex3 source | 100 | 92.7 | 100 | 76.7 | 54.0 | 92.0 | 84.0 | 85.6 |
| B: retarget only | 44.0 | 1.3 | 0.0 | 10.7 | 28.0 | 28.7 | 12.0 | 17.8 |
| C: distilled (side experiment) | **100** | **38.7** | **100** | **47.3** | **93.3** | **100** | **88.7** | **81.1** |
| C: single seeds 0 / 1 / 2 | 100 / 100 / 95 | 100 / 67 / 41 | 100 | 59 / 37 / 31 | 75 / 70 / 60 | 93 / 97 / 98 | 82 / 59 / 77 | 86.9 / 75.7 / 71.6 |
| PPO from scratch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Revo2 scripted teacher | 100 | 81.3 | 100 | 47.3 | 69.3 | 86.0 | 87.3 | 81.6 |

**Findings.**
- **Stage B.** Retargeting alone fails most on the thin rod (1%) and the tall plank (0%), the two objects whose cross-sections are furthest from the training objects. We have not diagnosed these failures one by one. Stage C fixes the tall plank completely (100%).
- **Stage C extends the source's reach outward:**
  - far pose: 93% vs 54%;
  - outer pose: 100% vs 92%.
- **Where Stage C loses:**
  - *Near pose (47 vs 77%).* Failures happen at reach and grasp, and the scripted teacher is also 47% there. The Revo2 arm configuration close to the body is a reachability limit, not a correction the residual has learned.
  - *Thin rod (39 vs 93%).* Failures are drops during the two-hand hold (60 of 92). **Seed 0 alone scores 100%**, but the three seeds close their fingers on a thin rod differently, and averaging their corrections produces a weaker grip than any one of them. The distilled model inherits this from its teacher. This is a real cost of averaging, and validation could not see it because it has no held-out object.
- **No tuning on these numbers.** Fixing the thin rod honestly would need a validation object and then a new, untouched test object, so it is listed as future work.

## 16. Back to a single PPO run (released Stage C)

- **Why.** The assignment asks for simplicity and reproducibility, and for an exact statement of what is updated. The ensemble (§13) adds a combination step, and distillation (§14) adds a second training stage. Both serve one goal: lowering seed variance on a held-out configuration.
- **What the side experiment showed.**
  - Averaging helps where the seeds make *uncorrelated* mistakes: C5 72.9 → 96.7–98.0%, and excess-force episodes 8.0 → 0.5–0.7%.
  - It hurts where they use *incompatible* strategies. On the thin rod, seed 0 scores 100% but seeds 1 and 2 only 67% and 41%, and the averaged grip holds 29–39%.
  - A behavioural comparison on about 15 k states shows the seeds do not share one correction. Each seed's correction differs from the distilled model by 0.12–0.14 per step (the correction itself averages 0.14; R² ≈ 0). The distilled model matches the average (R² 0.99), not any one seed.
- **Decision (DEVIATIONS L26).**
  - Stage C is one PPO residual run (`make train-C`). The method is reported over three seeds pooled, so the spread is visible: C1–C5 93.7%, extended set 78.1%.
  - The released checkpoint is seed 0 (97.1%, 86.9%), named the export as the first run before any test result.
  - Validation does not separate the seeds (87.5 / 88.0 / 85.0%). Seed 0 also happens to score best on the test sets, which is why the pooled numbers are the headline.
- **Exactly what is updated.** One new residual actor: `policy_net.0` 185→256, `policy_net.2` 256→256, `action_net` 256→24, 119,576 parameters. Its critic (113,665 parameters) is used only in training. All 612,378 source parameters, the retargeting maps and every controller module are unchanged.

---

## Videos

`results/videos/before_after/`: each file shows the same episode (configuration and seed) three times, side by side:

1. Stage A: the Dex3 source policy;
2. Stage B *before* fix 8: joint-state map;
3. Stage B *after* fix 8: grasp-frame retargeting.

`results/videos/stages/`: Stage A, Stage B and Stage C (seed 0, released) side by side, 3 episodes for each of C1–C12.

`results/videos/stages_ensemble/` (C1–C5, 4 episodes each) and `results/videos/stages_distilled/` (C1–C12, 3 each): the same layout with the side-experiment models as Stage C.

Episodes are the first evaluation seeds of each configuration (`1000000`, `1000001`), not picked by outcome. The overlay gives the stage, robot, configuration, seed, object, time and task phase, and a banner gives the outcome. `index.json` lists every file and its outcomes. Rendered with `scripts/render_videos.py`.
