---
title: "Assignment 2: Bottle into a holder with a GR00T / SONIC stack on G1 + Revo2 Touch"
subtitle: "Technical pipeline: low-data fine-tuning and sim-to-real transfer"
date: "December 2026"
---

## Summary

The new capability is **bimanual bottle insertion**. The right hand picks a bottle up from the table and hands it to the left hand. The left hand turns it upright and lowers it into a tube holder with 4–8 mm of radial clearance. Compared with the Assignment 1 handover, the task adds two skills: in-hand reorientation, and a contact-rich insertion where touch matters.

The control stack is used as NVIDIA releases it:

- **GR00T N1.7-3B** (System 2) plans action chunks from camera, language and proprioception.
- **GEAR-SONIC** (System 1) turns its 64-D motion tokens into 29 body joint targets at 50 Hz and keeps the robot balanced.

The one structural change is the hands. The released G1 + SONIC action space carries 7 joints per hand, the size of the Dex3. The Revo2 has 6 actuated joints and fingertip touch. We keep the G1 + SONIC embodiment and its pretrained encoders, remap the hand dimensions onto the Revo2 and add touch, and add a small tactile hand controller.

Training uses mostly simulation. Synthetic episodes are generated from 20 simulated teleoperation demos and mixed with about 70 real teleoperation demos. Only the action head and the embodiment encoders are fine-tuned; the vision-language model and SONIC stay frozen. Hardware validation runs in six gated stages, each with an explicit pass criterion.

## 1. Chosen task

| | |
|---|---|
| **Robot** | Unitree G1_29DoF standing at a table (SONIC keeps balance; no walking), BrainCo Revo2 Touch on both wrists |
| **Task** | Right hand grasps a bottle lying on the table and hands it to the left hand. The left hand turns it upright and inserts it into a tube holder, then releases. |
| **Objects** | Rigid bottles, 4–6.5 cm diameter, 15–22 cm long, 0.1–0.5 kg. Held out: a tapered bottle and a square-section bottle. |
| **Holder** | Tube 6 cm deep, 4–8 mm radial clearance, placed anywhere in a 20 × 30 cm area. Held out: 4 mm clearance. |
| **Success** | Bottle seated (bottom within 1 cm of the holder base), tilt below 10°, hands released, no drop. Peak fingertip force stays under the limit throughout. |

**Why this task.**

- **The new skills are bounded.** The first half is the handover, which Assignment 1 shows this robot can do. The new parts, turning the bottle upright and inserting it with millimetre clearance, are hard for exactly the reasons the assignment cares about. The policy has to use the Revo2's opposable thumb to hold a rotating object, and it needs touch to feel contact with the holder rim.
- **It is measurable.** Success, tilt, contact forces and the failure mode are all measurable in simulation and on hardware.

## 2. System architecture

![System architecture. Top: offline data and training. The 20 simulated teleoperation demos are multiplied by the synthetic-data step; real demos go into the training mix directly. Middle: the deployed stack. Fine-tuning trains only the embodiment encoders and the DiT head. Colour shows what is frozen, new or fine-tuned.](assignment2_architecture.png){width=94%}

**Control stack.**

- **Observations:** the G1 head RGB-D camera, a task prompt ("put the bottle in the holder"), the 29 body joint positions, 2 × 6 Revo2 joint positions, and 2 × 5 fingertip normal forces.
- **GR00T N1.7** outputs action chunks (horizon 40 in the N1.7 default configuration). Each step is a 64-D SONIC motion token plus 2 × 6 Revo2 joint targets.
- **GEAR-SONIC** decodes the token into 29 body joint targets at 50 Hz. It runs unchanged: the robot stands and SONIC owns balance. In NVIDIA's SONIC workflow the VLA re-plans at about 2.5 Hz while SONIC runs at 50 Hz.
- **Hand controller (new, about 100 Hz, not learned):** passes the VLA's hand targets through, with one reflex. If tactile slip is detected (tangential force rising, or normal force dropping on a loaded finger), it tightens the grip along the current closing direction, up to a force cap. The handover and the reorientation are where the grip is most likely to slip. A chunk is executed without looking at the scene until the next re-plan, so the policy alone reacts to a slip late; the reflex covers that gap.
- **Safety supervisor:** sits between all commands and the robot (§7).

**Plant.** Training and synthetic data run in Isaac Lab, which SONIC is trained in. A MuJoCo sim-to-sim check uses the Assignment 1 Revo2 assets; SONIC ships a MuJoCo sim-to-sim path. The real robot runs SONIC on the onboard Jetson and the VLA on a GPU server over Ethernet. Sim and real present the same interface, so the same evaluation harness runs on both.

## 3. Pretrained GR00T / SONIC adaptation strategy

| Component | Treatment | Reason |
|---|---|---|
| GR00T VLM (Cosmos-Reason2-2B: vision + language) | **Frozen** | Keeps the pretrained perception and language. This is also the repo's default fine-tuning setup (backbones frozen; projector, DiT and VLLN trained). |
| G1 + SONIC state / action encoders and decoder | **Reused, fine-tuned** | Start from the `UNITREE_G1_SONIC` weights. The body part (64-D token, 29 body joints) is unchanged; the 2 × 6 Revo2 joints are remapped into the 7 + 7 hand slots, and the 2 × 5 touch channels go into unused state slots (see below). |
| DiT flow-matching action head | **Fine-tuned** | Learns the reorientation and insertion behaviour. |
| GEAR-SONIC encoder / decoder | **Frozen** | Balance and whole-body motion quality are what we least want to disturb. The task only needs standing reach. |
| Hand controller, safety supervisor | **Hand-written** | Small, inspectable and testable on a bench before any learning is involved. |

**Starting checkpoints**, as released:

| | Isaac-GR00T **N1.7-3B** | GEAR-SONIC **v1.1** |
|---|---|---|
| Version and licence | tag `n1.7-release`, April 2026; code Apache-2.0, weights NVIDIA Open Model License | July 2026; same licences |
| Original embodiment | Cross-embodiment: bimanual arms, semi-humanoids and humanoids, selected by an embodiment tag. `UNITREE_G1_SONIC` is the G1 with SONIC and 7-joint Dex3 hands. | Unitree G1_29DoF (whole body; hands not included) |
| Observation | Camera images, language instruction, proprioceptive state, embodiment ID | Motion reference (G1 motion, SMPL pose or teleoperation) and robot proprioception |
| Action | Chunk of 40 future actions. For `UNITREE_G1_SONIC`: 64-D SONIC motion token + 7 + 7 hand joints | 29 joint targets, decoded from 64-D universal motion tokens |
| Control frequency | Embodiment-dependent; about 2.5 Hz re-planning in the SONIC workflow | 50 Hz |
| Task distribution | About 20 k hours of egocentric human video plus robot demonstrations across many manipulation tasks | Large-scale human motion capture retargeted to the G1: tracking of whole-body motion, not manipulation |

Other open-source components, pinned like the checkpoints: Isaac Lab 3.1 with Mimic / AutoData (BSD-3), Cosmos-Transfer (NVIDIA Open Model License), the LeRobot v2.1 data format (Apache-2.0), and the PICO teleoperation client from the SONIC repository.

The `UNITREE_G1_SONIC` embodiment tag is the documented collect → fine-tune → deploy path for the G1 with SONIC.

**Reusing the embodiment encoders.** GR00T maps each embodiment's state and action into its shared token space with small embodiment-specific MLPs: a state encoder, an action encoder and an action decoder (GR00T N1 paper). Those for `UNITREE_G1_SONIC` are already trained for this robot's body. N1.7 pads state and action to a fixed maximum size, so we keep that embodiment and its weights rather than registering a new one:

- **Body:** the 64-D token and 29 body joints are identical, so those weights carry over unchanged.
- **Hands:** each Revo2 joint is written into the Dex3 hand slot it corresponds to, using the Assignment 1 joint correspondence. The seventh slot is held at its mean value. The decoder's hand outputs are mapped back to the 6 Revo2 joints the same way.
- **Touch:** the 2 × 5 fingertip forces fill unused, zero-padded state slots. Their encoder weights start near zero, so the pretrained behaviour is unchanged at the start of fine-tuning.

This warm start keeps more of the pretrained policy and needs less data than training new encoders, and it reuses the Assignment 1 correspondence as the initialisation. If it proves impractical in the N1.7 code, the fallback is `NEW_EMBODIMENT` with its own `modality.json` and freshly trained encoders.

Existing G1 + SONIC datasets recorded with 7-joint hands can still join the training mix: the Assignment 1 retargeting layer maps the 7 hand joints onto the 6 Revo2 joints. That data teaches arm and body motion; only Revo2 data teaches the grasp itself.

**Comparisons** (the same three-stage logic as Assignment 1). Every variant is evaluated on the same configurations:

- the scripted privileged controller (sim upper bound);
- a small per-step state-based policy (the Assignment 1 source architecture) trained on the same mix in simulation. It checks that the chunked flow head earns its cost: a flow head needs more data, and especially more recovery data, before it beats a simple regressor on a task like this;
- fine-tuning on real data only;
- real + synthetic, without touch;
- the full pipeline.

This isolates the value of the synthetic data and of tactile sensing. If the frozen vision fails on the holder (M6 shows misaligned insertions), the next step is to unfreeze the top vision layers. Adapters are a fallback; the repo does not document LoRA, so we would have to add it.

## 4. Simulation fine-tuning strategy

1. **Assets.** Replace the G1's hands with the Revo2 in Isaac Lab: kinematics, collision, inertia and actuator limits, as in Assignment 1 §1.2. Model the fingertip pads as contact sensors that report the normal force per finger, the same 5 channels per hand the real hand will provide after calibration. Sim and real then expose the same touch signal.
2. **Behaviour cloning fine-tune.** Fine-tune GR00T (`launch_finetune.py`) on the co-training mix (§5) for about 20 k steps (the documented SONIC recipe, 4+ GPUs).
3. **Closed-loop correction.** Behaviour cloning alone drifts during long contact phases. A privileged state-based teacher trained with PPO in Isaac Lab labels the states the student actually visits (DAgger). Two Assignment 1 findings shaped this step:
   - a bounded, zero-initialised correction on a frozen base kept the source behaviour intact;
   - expressing the object in the grasp frame was what made the hand transfer work.

   So the teacher sees the bottle pose in the palm frame, and DAgger labels are only added for the phases where the student's success is lowest (M6).

   The teacher must be memoryless: its label has to be a function of the current state only. A scripted controller with stage timers, retry counters or stored references gives wrong labels in the states the student reaches on its own, and DAgger then makes the student worse. Assignment 1 hit this: a memoryless rewrite of the scripted expert lost too much performance, and what worked was intervention-style DAgger, where the expert takes over from the student and only the expert's own steps are labelled. A PPO policy is memoryless by construction, which is one reason the teacher here is learned rather than scripted; intervention-style labelling remains the fallback.
4. **Domain randomisation:**
   - bottle size, mass and friction;
   - holder pose (±10 × 15 cm), holder clearance (5–8 mm in training) and table height (±3 cm);
   - actuator gains (±20%) and hand speed;
   - control latency (0–60 ms) and tactile noise and bias;
   - camera pose (±1 cm, ±2°), lighting and textures, and distractor objects.

   Latency is randomised because of Assignment 1: a 40 ms delay cut the source policy from 97% to 9%. The fine-tuned policy held 72%.
5. **Evaluation in simulation.** Six configurations, each run over many seeds and reported in aggregate:
   - C1 nominal;
   - C2 holder pose shift;
   - C3 physics shift (friction, mass, gains, +40 ms latency);
   - C4 held-out bottles;
   - C5 held-out 4 mm clearance;
   - C6 visual shift.

   Metrics M1–M6, mapped to this task:
   - M1: success;
   - M2: wrist tracking error against the SONIC command, and bottle-axis error at the moment of insertion;
   - M3: falls, drops, holder-rim strikes above a force threshold, and joint-limit hits;
   - M4: completion time and the control rates achieved;
   - M5: teleop hours, sim episodes, GPU hours;
   - M6: failure categories (grasp miss, handover drop, slip in reorientation, jam at the rim, topple on release).

**Compute (planning estimate).** About 20 k fine-tuning steps on 4–8 H100-class GPUs (one to two days including DAgger rounds), plus about one GPU-day for the PPO teacher. Synthetic generation runs in parallel Isaac Lab environments.

## 5. Synthetic data generation strategy

| Source | Volume | What it contributes |
|---|---|---|
| Mimic-style generation from 20 sim teleop demos | ~5 k successful episodes | Isaac Lab Mimic (AutoData from Isaac Lab 3.1) splits each demo into object-relative segments (grasp, handover, upright, insert) and replays them for new bottle and holder poses. This needs task-space actions, which the SONIC teleop records. |
| PPO teacher rollouts with injected action noise | ~2 k episodes + DAgger labels | Recovery behaviour: the teacher's corrections from states off the demonstrated path, such as a loosened grip in the handover or a rim contact. |
| Visual augmentation (Cosmos-Transfer) | applied to rendered episodes | Photoreal variation of lighting, textures and backgrounds, closing the visual gap without changing the actions. |

**Generation details that matter for this task.**

- **Per-arm segments.** Each arm follows its own sequence of reference frames: the right hand works relative to the bottle's starting pose, and the left hand relative to the bottle at the moment it takes it, then relative to the holder. One shared frame per segment breaks the handover.
- **Source selection.** Hand commands are replayed as recorded, so a grip recorded on a thick bottle does not close on a thin one. Each new scene draws its source demo from the few seeds closest in bottle size.
- **Smooth joins.** Transformed segments do not meet exactly, so position and orientation are interpolated across each boundary.
- **Same timing at record and replay.** The replay is open-loop, so the seed demos and their replays use the same control delay. Robustness to latency comes from randomisation in the teacher and DAgger data, not from generated episodes.
- **Expect a modest yield.** Open-loop replay fails often, mostly by dropping the bottle in the handover, so the attempt budget is several times the target count.

Replicated clean demos teach the nominal motion but not recovery. A policy trained on them alone tends to fail on the first drift it has never seen. That is why the noisy teacher rollouts and the real recovery demos (§6) are part of the mix from the start, not an afterthought.

Every synthetic episode is replayed in simulation. It is kept only if it succeeds, stays under the force limit and is smooth. Video world-model data (GR00T-Dreams: Cosmos Predict + inverse dynamics) is limited to the reach and handover phases. Those are mostly visual, while generated video cannot be trusted for millimetre-scale contact.

## 6. Minimum real-world / teleoperation data strategy

Teleoperation uses NVIDIA's documented SONIC setup:

- a PICO VR headset drives the whole body;
- hand tracking is retargeted to the 6 Revo2 joints;
- data is recorded as LeRobot v2.1.

| Set | Size | Purpose |
|---|---|---|
| Sim teleop seeds | 20 demos (~20 min) | Input to the synthetic generation in §5 |
| Real demos | 50 demos: 3 bottles × 2 holders × varied poses | Real contact, real vision; the documented minimum is 50–100 |
| Real recovery demos | 20 demos | Re-grasp after a slip, lift and retry after a jam. Recovery data is worth more per demo than more clean demos |
| Real validation | 10 demos, never trained on | Offline action error and a stopping criterion |
| Calibration | ~10 min | Tactile against a load cell, camera extrinsics, hand joint offsets |

That is about 1.5 hours of operator time. The sampling ratio is roughly sim : real = 4 : 1, with real data weighted up in the last fine-tuning epochs. More data is collected only against the dominant real failure mode (M6), in batches of 25 demos. The data budget is reported as part of M5.

## 7. Sim-to-real strategy

**Calibration.**

- **Hand:** Revo2 joint offsets and speed limits. Fingertip tactile mapped to newtons against a reference load cell, so the sim's 5-channel touch signal means the same thing on hardware.
- **Camera:** head camera intrinsics, and its pose relative to the pelvis.
- **Ground truth:** holder pose measured with a fiducial during evaluation only, never as a policy input.
- **System identification:** the arm and hand gains feed the randomisation ranges in §4.

**Control rate and latency.**

| Loop | Rate | Location |
|---|---|---|
| SONIC body control | 50 Hz | Onboard Jetson (TensorRT) |
| Joint PD | Robot's standard low-level rate | Unitree low-level control |
| Hand controller | ~100 Hz | Onboard |
| GR00T | Re-plans at ~2.5 Hz | GPU server |

GR00T's measured call time with TensorRT is about 23–25 ms on H100 / RTX PRO 6000, 77 ms on Jetson AGX Thor and 149 ms on Orin. An offboard GPU therefore keeps the whole replan cycle well inside 400 ms. Chunking hides that latency, and training with 0–60 ms randomised delay covers network jitter. A watchdog switches SONIC to a hold-pose command if no fresh chunk arrives within 1 s.

**Safety limits** (enforced by the supervisor, independent of the learned policy):

- **Grip force:** commanded fingertip force capped at 15 N (the Revo2 is rated to about 50 N).
- **Joints:** joint and velocity limits at 80% of the hardware values.
- **Workspace:** a wrist box above the table, so the hands cannot reach the body or under the table.
- **Fall response:** tactile overload or SONIC fall detection triggers a damped stop.
- **Operator:** a hardware e-stop, with an operator present for all runs.

**Staged hardware validation.** Each gate must pass before the next stage. S0 is the only check that is not on hardware. All training stays in Isaac Lab; MuJoCo is a second physics engine with a different contact model. A policy that only works in Isaac Lab is exploiting that simulator's contact behaviour and would also fail on the robot, so this check catches it at no hardware cost. NVIDIA ships the same MuJoCo check for SONIC, and the Revo2 MuJoCo model from Assignment 1 already exists. MuJoCo renders differently, so S0 tests physics and control rather than vision.

| Stage | Test | Pass criterion |
|---|---|---|
| S0 | Sim-to-sim: Isaac Lab policy in MuJoCo, with no retraining | Success within 10 points of Isaac Lab on C1–C3 |
| S1 | Bring-up on a gantry: SONIC standing, supervisor limits, e-stop, watchdog | Every limit triggers in a deliberate test |
| S2 | Hands on the bench: grasp, rotate the bottle by 90° with the slip reflex, tactile check | No slip in 20 rotations; touch within 10% of the load cell |
| S3 | Replay of sim/teleop trajectories without an object | Wrist tracking error within 1.5× of sim |
| S4 | Closed loop with a foam bottle and a 12 mm clearance holder | ≥ 70% success over 20 trials, no safety stops |
| S5 | Full task, real bottles, 6 mm clearance | 3 configurations × 20 trials, M1–M6 reported against sim |

## Risks and limitations

- **This is a proposed pipeline.** Data volumes, compute and the stage thresholds are planning estimates, to be revised after S0–S2.

- **Tactile gap.** Simulated contact forces are idealised. Reducing touch to calibrated per-finger normal forces, and randomising its noise and bias, limits the gap. If S2 shows it is not enough, touch is dropped from the policy input and kept only in the reflex.
- **Slow reaction of a chunked policy.** Executing chunks blind between re-plans delays the response to a slip in the handover. Mitigations: the tactile reflex, shorter execution windows during contact phases, and the per-step baseline (§3) as a fallback if the flow head does not catch up.
- **Revo2 assets.** We found no published Isaac Lab Revo2 asset. We would build it from the BrainCo URDF as in Assignment 1 and check it against bench measurements.
- **Moving targets.** Versions move quickly (Isaac Lab Mimic is already deprecated in favour of AutoData). The pipeline pins exact tags and checkpoints.

## Sources

- GR00T-WholeBodyControl / GEAR-SONIC: <https://github.com/NVlabs/GR00T-WholeBodyControl>. Docs and VLA workflow: <https://nvlabs.github.io/GR00T-WholeBodyControl/>. Model card: <https://huggingface.co/nvidia/GEAR-SONIC>. Paper: arXiv 2511.07820.
- Isaac-GR00T (N1.7, fine-tuning, embodiment tags, deployment latency): <https://github.com/NVIDIA/Isaac-GR00T>.
- Isaac Lab Mimic and its deprecation notice: <https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/features/imitation-learning/teleop_imitation.html>.
- GR00T-Dreams / Cosmos: <https://developer.nvidia.com/blog/enhance-robot-learning-with-synthetic-trajectory-data-generated-by-world-foundation-models/>.
- Revo2 Touch specifications (reseller data): <https://www.americansatellite.us/Brainco-Revo2touch-Revo-2-Touch.htm>.
