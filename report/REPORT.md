# Transferring a Dex3-1 bimanual handover policy to BrainCo Revo2 Touch hands on a Unitree G1_29DoF

Skylark Labs Robotics take-home, Assignment 1 (manipulation embodiment transfer). Simulation: MuJoCo,
fixed-base G1_29DoF, 50 Hz policy and 500 Hz physics. All training ran on CPU, with 0 real or teleoperated samples.

![Architecture](architecture.png)

## 1. Summary

A frozen Dex3 handover policy is moved to Revo2 hands in two steps:

- **Stage B:** a fixed retargeting layer, with no learning.
- **Stage C:** one small residual network, trained in a single PPO run, that corrects the retargeted commands.

Task success, 150 episodes per cell (`results/RESULTS.md`). Stage C is reported over 3 independent training seeds (450 episodes per cell) so the seed spread is visible; the released checkpoint is seed 0.

| | C1 nominal | C2 pose shift | C3 physics shift | C4 held-out object | C5 held-out pose | mean | C6–C12 extended held-out (mean of 7) |
|---|---|---|---|---|---|---|---|
| **A**: Dex3 source on Dex3 | 100 | 97.3 | 98.0 | 100 | 93.3 | 97.7 | 85.6 |
| **B**: frozen source on Revo2, retargeting only | 24.0 | 26.7 | 28.0 | 73.3 | 18.7 | 34.1 | 17.8 |
| **C**: B + one trained residual network, 3 seeds pooled | **100** | **95.8** | **100** | **100** | **72.9** | **93.7** | **78.1** |
| C, released checkpoint (seed 0) | 100 | 96.0 | 100 | 100 | 89.3 | 97.1 | 86.9 |
| PPO from scratch, same budget, no source | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Main findings.**

1. **Retargeting fails for identifiable reasons, and fixing them needs no learning.** Five retargeting maps scored 0%. The cause was not fingertip accuracy, which was best in the variant that failed most completely. The cause was that the source policy's *closed-loop cues* did not transfer:
   - the hand posture at which it decides the grasp is complete;
   - the object orientation inside the grip, because the Revo2 thumb twists the bar 30–55°.

   A grasp-frame correspondence, calibrated from Dex3 rollouts only, raises Stage B from 0% to 34% (§4).
2. **A bounded residual on the frozen source restores the task on Revo2.** It reaches 100% on C1, C3 and C4 and 93.7% overall. The same budget and reward without the source policy gives 0%, and removing the source action at test time also gives 0%. The capability comes from the transferred policy (§5).
3. **Generalisation has limits, and they are reported.** The held-out pose depends on the training seed (C5: 89 / 71 / 59%). On seven more held-out configurations, defined before testing, Stage C is close to the source on average (78.1% vs 85.6%). It beats the source at the far pose (68% vs 54%) and is weaker at the near pose (42% vs 77%) and on a thin rod (69% vs 93%) (§6).

## 2. Setup

**Task.** The right hand picks up a 24 cm bar lying on a stand and lifts it. It then hands the bar to the left hand, which places it on a target stand. There are seven phases, and success means the bar rests on the target stand, level and still. All phases are observed in closed loop.

**Embodiments** (`results/hand_spec.md`). Both use the same G1_29DoF body from the official Unitree URDF, with the same arms, IK and arm PD gains. Only the hands differ.

| | Dex3-1 | Revo2 Touch |
|---|---|---|
| Fingers / joints / actuators | 3 / 7 / 7 (independent) | 5 / 11 / 6 (5 distal joints coupled by linkages) |
| Palm-to-fingertip, open hand | 12–13 cm | 8–11 cm |
| Thumb | swings in a plane opposite two fingers | metacarpal rotation into opposition |
| Tactile in the model | tip touch sensors | 5 fingertip touch sensors |
| Real control loop | 100 Hz DDS | 100 Hz serial ↔ DDS (`brainco_hand_service`, Modbus at 460,800 baud) |

**Evaluation.** 50 trials × 3 seeds per configuration, with seeds fixed and shared across stages. Intervals are 95% Wilson.

- C1–C5 test matrix: `configs/eval_matrix.yaml`.
- Extended held-out set C6–C12: `configs/heldout_extended.yaml`.
- Validation set, used only for model selection: `configs/validation.yaml`, with its own seeds.

**Source policy** (`checkpoints/dex3_source_v3.md`). No public Dex3 bimanual handover checkpoint exists. With the recruiter's approval we trained one and froze it before any transfer work (DEVIATIONS D1).

- Training: an MLP (3 × 512), trained by BC plus DAgger from a privileged scripted expert.
- Inputs and outputs: 137-D observation (proprioception plus object state) and 26-D action (palm pose deltas and hand targets).
- Stage A score: 97.7% on C1–C5.

## 3. What is retained, frozen, retargeted, replaced and fine-tuned

| Component | Status |
|---|---|
| G1 body, arm kinematics, IK, arm PD gains, 50 Hz action interface | **Retained** |
| Dex3-1 hands | **Replaced** by Revo2 Touch: official Unitree URDF grafted at `*_wrist_yaw_link`, mimic joints turned into equality constraints, PD actuators, touch sensors |
| Source policy π_src (all weights and its observation normalisation) | **Frozen**: never updated (sha256 in its model card) |
| Observations (Revo2 → Dex3) | **Retargeted** by fixed maps. Hand posture uses the inverse grasp-synergy chain map; while holding, the posture is the Dex3 holding posture. Palm and object poses are re-expressed in the Dex3 grasp frame |
| Actions (Dex3 → Revo2) | **Retargeted** by fixed maps. Palm targets go through the grasp frame; 7 Dex3 finger joints map to 6 Revo2 actuators through the aperture-chain synergy |
| Grasp-frame calibration | **Computed once** from Dex3 source rollouts (`configs/dex3_hold_frame.json`); no Revo2 data |
| Residual policy (new module) | **Trained**: the only learned module in Stage C (exact layers below). Its output is bounded (palm ×0.3, fingers ×0.5) and its output layer starts at zero, so training starts exactly at Stage B |

**Exactly which parameters are updated** (`checkpoints/revo2_gf_ppo_s0/MODEL_CARD.md`):

| Module | Layers | Parameters | During Stage C |
|---|---|---|---|
| Source policy π_src | `net.0`, `net.3`, `net.6`, `net.9`: linear 137→512→512→512→26; `net.1`, `net.4`, `net.7`: LayerNorm; stored observation normalisation | 612,378 | **frozen** (byte-identical to Stage A) |
| Retargeting layer | inverse and forward maps, grasp frame | 0 learnable | **fixed** (one calibration file from Dex3 rollouts) |
| Arm IK, arm PD gains, Revo2 PD gains | controller modules | set when the models are built | **unchanged** |
| Residual actor (used at deployment) | `policy_net.0` 185→256, `policy_net.2` 256→256, `action_net` 256→24, SiLU | 119,576 | **trained** |
| Exploration noise `log_std` | 24 values | 24 | trained, used only for sampling during training |
| Residual critic | `value_net` 185→256→256→1 | 113,665 | trained, used only during training, not deployed |

No adapter is inserted into the source network, no head is replaced, and no normalisation statistic of the source changes. Correspondence details: `configs/correspondence.yaml`.

## 4. Why retargeting fails, and what fixed it (before any fine-tuning)

Each Stage B variant was run on all 750 test episodes, and its failure was traced to a mechanism. Full analysis: `results/stageB_failure_analysis.md`, `docs/FINDINGS.md` §5–8.

| Variant | Success | Mechanism of failure |
|---|---|---|
| Joint-name linear map | 0% | "Open" is not mapped to "open". The open Revo2 thumb appears to the policy as a Dex3 thumb pinned at both joint limits, a state it never saw. The policy closes the hand in place (F1, reach failure). |
| Fingertip least squares (ring/pinky follow or tuck) | 0% | Reproducing the Dex3 pre-shape's fingertips forces the Revo2 hand half-closed during the reach. The policy sees a closing hand and hovers 11 cm from the bar. This variant had the *lowest* fingertip error (16 mm), so tracking error is the wrong objective. It also took 25 ms per step, over the 20 ms budget. |
| Grasp-synergy chain map | 0% | The approach and grasp transfer: 98% touch, 85% hold. But on Dex3 the policy commits to the lift when the measured closure reaches 7.8 of 8 along the chain, and the Revo2 hand stops on the bar at about 6. The policy waits for a cue that never comes (F3). |
| + contact-aware posture | 0% | Shows a closed Dex3 hand while holding. The lift starts, but the policy then puts the bar back and "re-grasps". |
| **+ grasp-frame virtual palm** | **34%** | Comparing inputs on Revo2 and Dex3 at the same task moment found two large gaps. The object's orientation in the hand was off by up to 58 SD, because the opposed Revo2 thumb twists the bar 30–55° while closing. The reported hand posture lacked the Dex3 squeeze. **Fix:** while holding, the policy sees and steers a virtual Dex3 palm placed where a Dex3 hand would hold this object, and sees the Dex3 holding posture. The object pose stays true, so the other hand aims at the real bar. |

**What remains after the fix** (494 failed episodes):

- 111 reach failures (F1): the rotated Revo2 thumb meets the stand lip;
- 192 slips at the lift (F3);
- 103 placement errors (F8);
- 68 carry drops and release failures (F6, F7);
- 20 others (F2, F4, F5).

These are dynamics mismatches that a static map cannot remove: grip force, finger length and contact geometry. That makes them the target for Stage C.

**Caveat.** The diagnosis used 20-trial subsets of C1/C2. No number was tuned on them, but the design was examined against them.

## 5. Stage C: a residual on the frozen source

**Method** (DEVIATIONS L18–L20, L26). One command: `make train-C`.

- PPO on the residual only, on the grasp-frame Stage B base, using the training distribution only.
- Reward: task-phase progress, a −5 drop penalty and 0.005·‖correction‖².
- Recipe and budget (10 M steps, final checkpoint) were fixed before training. The same recipe was run with 3 seeds to measure its spread.
- Seed 0 is the released checkpoint. It was named the export as the first run, before any test result. Validation does not separate the seeds (V1 / V2 means 87.5 / 88.0 / 85.0%).

| Cost (M5), one run | |
|---|---|
| Simulated experience | 10 M steps, 72 k episodes (seed 0) |
| Wall clock | 2.0 h on CPU with 36 environments (seeds 1 and 2: 4.5 h with 13 environments) |
| Demonstrations, real or teleop data | none |

**Side experiment, not deployed: reducing seed variance.** Averaging the three seeds' corrections (an ensemble) raises C5 to 96.7%, and distilling that average into one network gives 99.3% on C1–C5 (`docs/FINDINGS.md` §13–14). Both add pipeline stages for one configuration's gain. Both also lose the thin rod (29–39% against seed 0's 100%), because averaging incompatible grips weakens the grip. Results, checkpoints and videos are kept, but the released system is the single run.

**Preservation (assignment 1.5).**

- *Parameters:* all source, retargeting and controller parameters are unchanged.
- *Behaviour:* the correction is 40% of the executed action magnitude for seed 0 (0.40–0.56 across seeds). It is mostly palm motion (0.87 of the palm command against 0.27 of the fingers), and much of it removes waiting time the source inherited (completion 1.7 s vs 5.9 s).
- *The trade-off was measured.* A 6× larger correction penalty lowers the share to 0.30 and keeps C1–C4 at 99–100%, but drops C5 to 5%. Keeping more of the source's motion inside the training range costs the held-out pose on Revo2.

**Is it really transfer?**

| Control | C1–C5 mean |
|---|---|
| PPO with no source (same reward, network, inputs and 10 M steps; full action authority) | 0% |
| Released residual (seed 0) with the source action removed | 0% |
| BC from scratch on the scripted Revo2 teacher | 70.9% (C5 15%) |
| Scripted Revo2 teacher itself | 87.3% |

## 6. Results

**All required metrics, C1–C5 pooled** (`results/RESULTS.md`):

| Stage | grasp | handover | success | drops | hand–table contact | excess-force episodes (>15 N) | fingertip / wrist error | completion | inference |
|---|---|---|---|---|---|---|---|---|---|
| A | 99.6 | 97.7 | 97.7 | 2.1 | 7.3 | 0.4 | 16 / 8 mm | 5.9 s | 0.5 ms |
| B | 80.1 | 49.6 | 34.1 | 32.5 | 40.5 | 15.7 | 21 / 10 mm | 3.7 s | 2.0 ms |
| C, 3 seeds pooled | 99.1 | 94.9 | 93.7 | 4.8 | 2.8 | 8.0 | 34 / 15 mm | 1.9 s | 2.9 ms |
| C, seed 0 (released) | 98.9 | 97.6 | 97.1 | 1.5 | 2.1 | 0.7 | 32 / 15 mm | 1.7 s | 2.9 ms |

- There are no joint-limit episodes in any stage.
- Stage C's tracking error is measured against the *retargeted* targets, which the residual moves away from on purpose.
- The base is fixed, which the assignment allows, so M3 balance is reported as contacts, drops and forces.

**Extended held-out set** (`results/plots/heldout_extended.png`):

| | C6 ellipsoid | C7 thin rod | C8 tall plank | C9 near | C10 far | C11 outer | C12 inner |
|---|---|---|---|---|---|---|---|
| A | 100 | 92.7 | 100 | 76.7 | 54.0 | 92.0 | 84.0 |
| B | 44.0 | 1.3 | 0.0 | 10.7 | 28.0 | 28.7 | 12.0 |
| C, 3 seeds pooled | 98.4 | 69.1 | 100 | **42.2** | 68.2 | 95.8 | 72.7 |
| C, seed 0 (released) | 100 | 100 | 100 | 58.7 | 74.7 | 92.7 | 82.0 |

- *C9, near pose:* Stage C fails at reach and grasp, and the scripted Revo2 teacher is also 47% there.
- *C7, thin rod:* strongly seed-dependent (100 / 67 / 41%). The failures are drops during the two-hand hold.
- We did not tune on these configurations.

**Robustness** (`results/ROBUSTNESS.md`; mean success over C1, C2 and C5; released checkpoint):

| Stage | no perturbation | +20 ms latency | +40 ms latency | 5 mm pose noise | 1 cm pose bias |
|---|---|---|---|---|---|
| A | 97 | 92 | 9 | 96 | 74 |
| C (seed 0) | 95 | 92 | 72 | 91 | 81 |

Pose sweep: inside the training range Stage C is at 96–100%. Outside it:
- *Stage C better:* yaw +50° (58% vs 4%), x 0.42 m (75% vs 17%).
- *Stage C worse:* yaw −40° (29% vs 92%), x 0.24 m (54% vs 79%).

**Failure modes (M6)** over all C1–C5 episodes:

| Stage | Failures | Main modes |
|---|---|---|
| A | 17 | 10 slips at the lift, 7 carry drops |
| B | 494 | see §4 |
| C, seed 0 | 22 | 14 slips at the lift, 3 carry drops, 3 placement errors, 2 reach failures |
| C, 3 seeds pooled | 141 | 87 slips at the lift, 22 carry drops, 15 placement errors, 11 release failures |

**Videos.**
- `results/videos/stages/`: A, B and C (seed 0) side by side, 3 episodes per configuration for C1–C12. Episodes are not picked by outcome.
- `results/videos/before_after/`: Stage B before and after the grasp-frame fix.
- `results/videos/stages_ensemble/` and `stages_distilled/`: the side experiment.

## 7. Limitations and deviations

- **Self-built source** (D1, approved). It was frozen before transfer work and is versioned with a hash.
- **Privileged object state** (L8). The policies read the simulator's object pose; a 1 cm bias costs Stage C 14 points (Stage A: 23). Perception is the second-ranked sim-to-real risk.
- **Revo2 actuator gains are assumed** (L3), and the tactile model is idealised. See `report/SIM2REAL.md`, which ranks latency, perception, hand model, force and workspace by measured sensitivity.
- **Seed sensitivity out of distribution** (§6). C5 ranges 59–89% across training seeds, and the thin rod 41–100%. One released run cannot hide this, so we report all three. Near poses are weak for every policy, including the scripted teacher.
- **Fixed base and CPU-only training**, both allowed. The upright humanoid is not balancing.
- **Model selection.** Since L21 every choice uses the validation set. Earlier Stage B design decisions looked at C1/C2 subsets (§4 caveat). Every rejected candidate is still reported: `docs/FINDINGS.md`, `docs/REVIEWER_QA.md`, `DEVIATIONS.md` (L1–L26).

## 8. Reproduce

```bash
make setup && conda activate skylark      # pinned: environment.yml + requirements.lock.txt
make assets test                          # fetch pinned upstream repos, build both MJCF models, 24 tests
make eval-A eval-B eval-C [QUICK=1]       # main table from the released checkpoints
make eval-ext validate results            # extended held-out set, validation, tables and plots
make train-C                              # optional: retrain Stage C, one PPO run (about 2 h on CPU)
```

A fresh clone produced the same episodes as the committed evaluation files: 75 of 75 for A and C, and 75 of 75 outcomes for B (one timeout episode differs by about 10⁻⁶ mm in tracking error). The clone used the same conda environment. Upstream versions and licences: `THIRD_PARTY.md`.
