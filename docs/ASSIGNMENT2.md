---
title: "Assignment 2: Bottle into a holder with a GR00T / SONIC stack on G1 + Revo2 Touch"
subtitle: "Technical pipeline: low-data fine-tuning and sim-to-real transfer"
---

## Summary

The new capability is **bimanual bottle insertion**. The right hand picks a bottle up from the table and hands it to the left hand. The left hand turns it upright and lowers it into a tube holder with 4–8 mm of radial clearance. Compared with the Assignment 1 handover, the task adds two skills: in-hand reorientation, and a contact-rich insertion where touch matters.

The control stack is used as NVIDIA releases it: **GR00T N1.7-3B** plans action chunks from camera, language and proprioception, and **GEAR-SONIC** turns its motion tokens into 29 body joint targets at 50 Hz and keeps the robot balanced. The one structural change is the hands: the released G1 + SONIC embodiment has 7-joint Dex3 hands, while the Revo2 has 6 actuated joints and fingertip touch. We keep that embodiment and its pretrained encoders, remap the hand dimensions and add touch, and add a small tactile hand controller.

Training is mostly in simulation: episodes generated from 20 simulated teleoperation demos, mixed with about 70 real ones. Only the action head and the embodiment encoders are fine-tuned; the vision-language model and SONIC stay frozen. Hardware validation runs in six gated stages, each with an explicit pass criterion.

## 1. Chosen task

| | |
|---|---|
| **Robot** | Unitree G1_29DoF standing at a table (SONIC keeps balance; no walking), BrainCo Revo2 Touch on both wrists |
| **Task** | Right hand grasps a bottle lying on the table and hands it to the left hand. The left hand turns it upright and inserts it into a tube holder, then releases. |
| **Objects** | Rigid bottles, 4–6.5 cm diameter, 15–22 cm long, 0.1–0.5 kg. Held out: a tapered bottle and a square-section bottle. |
| **Holder** | Tube 6 cm deep, 4–8 mm radial clearance, placed anywhere in a 20 × 30 cm area. Held out: 4 mm clearance. |
| **Success** | Bottle seated (bottom within 1 cm of the holder base), tilt below 10°, hands released, no drop. Peak fingertip force stays under the limit throughout. |

**Why this task.**

- **The new skills are bounded.** The first half is the handover, which Assignment 1 shows this robot can do. The new parts need exactly what the Revo2 adds: its opposable thumb to hold a rotating bottle, and touch to feel the holder rim.
- **It is measurable** in simulation and on hardware: success, tilt, contact forces and the failure mode.

## 2. System architecture

![System architecture. Top: offline data and training. The 20 simulated teleoperation demos are multiplied by the synthetic-data step; real demos go into the training mix directly. Middle: the deployed stack. Fine-tuning trains only the embodiment encoders and the DiT head. Colour shows what is frozen, new or fine-tuned.](assignment2_architecture.png){width=90%}

**Control stack.**

- **Observations:** the G1 head RGB-D camera, a task prompt ("put the bottle in the holder"), the 29 body joint positions, 2 × 6 Revo2 joint positions, and 2 × 5 fingertip normal forces.
- **GR00T N1.7** outputs action chunks (horizon 40 in the N1.7 default configuration). Each step is a 64-D SONIC motion token plus 2 × 6 Revo2 joint targets.
- **GEAR-SONIC** decodes the token into 29 body joint targets at 50 Hz. It runs unchanged: the robot stands and SONIC owns balance. In NVIDIA's SONIC workflow the VLA re-plans at about 2.5 Hz while SONIC runs at 50 Hz.
- **Hand controller (new, about 100 Hz, not learned):** passes the VLA's hand targets through, with one reflex. If touch shows a slip (normal force dropping on a loaded finger), it tightens the grip, up to a force cap. A chunk runs without feedback until the next re-plan, so the policy alone reacts to a slip late; the reflex covers that gap.
- **Safety supervisor:** sits between all commands and the robot (§7).

**Plant.** Training and synthetic data run in Isaac Lab, which SONIC is trained in; a MuJoCo check reuses the Assignment 1 Revo2 assets (§7). The real robot runs SONIC on the onboard Jetson and the VLA on a GPU server. Sim and real share one interface, so one evaluation harness runs on both.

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

Also pinned: Isaac Lab 3.1 with Mimic / AutoData (BSD-3), Cosmos-Transfer (NVIDIA Open Model License), LeRobot v2.1 (Apache-2.0) and the SONIC PICO teleoperation client.

**Reusing the embodiment encoders.** GR00T maps each embodiment's state and action into its shared token space with small embodiment-specific MLPs: a state encoder, an action encoder and an action decoder. Those for `UNITREE_G1_SONIC` are already trained for this robot, and N1.7 pads state and action to a fixed size, so we keep that embodiment and its weights:

- **Body:** the 64-D token and 29 body joints are identical, so those weights carry over unchanged.
- **Hands:** each Revo2 joint is written into the Dex3 hand slot it corresponds to, using the Assignment 1 joint correspondence. The seventh slot is held at its mean value. The decoder's hand outputs are mapped back to the 6 Revo2 joints the same way.
- **Touch:** the 2 × 5 fingertip forces fill unused, zero-padded state slots. Their encoder weights start near zero, so the pretrained behaviour is unchanged at the start of fine-tuning.

This warm start keeps more of the pretrained policy and needs less data than new encoders. Assignment 1 is a warning about the alternative: new input and output layers on a pretrained policy broke the behaviour it relied on, and RL fine-tuning never recovered a single success. If it proves impractical in the N1.7 code, the fallback is `NEW_EMBODIMENT` with its own `modality.json` and freshly trained encoders.

**Comparisons** (the same three-stage logic as Assignment 1). Every variant is evaluated on the same configurations:

- the scripted privileged controller (sim upper bound);
- the Assignment 1 architecture: a small flow-matching DiT (5 M parameters) on privileged object state, trained on the same mix in simulation. It checks that the 3B vision-language model earns its cost over a policy that is told where the bottle and holder are;
- fine-tuning on real data only;
- real + synthetic, without touch;
- the full pipeline.

This isolates the value of the synthetic data and of tactile sensing. If the frozen vision fails on the holder (M6 shows misaligned insertions), the next step is to unfreeze the top vision layers.

## 4. Simulation fine-tuning strategy

1. **Assets.** No published Isaac Lab Revo2 asset exists, so we build one from the BrainCo URDF, as in Assignment 1, and check it against bench measurements: kinematics, collision, inertia and actuator limits. Model the fingertip pads as contact sensors that report the normal force per finger, the same 5 channels per hand the real hand will provide after calibration. Sim and real then expose the same touch signal.
2. **Behaviour cloning fine-tune.** Fine-tune GR00T (`launch_finetune.py`) on the co-training mix (§5) for about 20 k steps (the documented SONIC recipe, 4+ GPUs).
3. **Closed-loop correction.** Behaviour cloning alone drifts during long contact phases. A privileged state-based teacher trained with PPO in Isaac Lab labels the states the student actually visits (DAgger). Two Assignment 1 findings shaped this step:
   - fine-tuning only the later layers of a flow policy, with its early layers frozen, recovered the source's performance on the new hands while changing its commands by only 9%; RL fine-tuning of a flow head is practical with DPPO;
   - expressing the object in the grasp frame was what made the hand transfer work, and that mapping had to be calibrated for each source policy.

   So the teacher sees the bottle pose in the palm frame, and DAgger labels are only added for the phases where the student's success is lowest (M6). The teacher is a small Gaussian policy on privileged state, so it is trained with ordinary PPO.

   The teacher's label must depend on the current state only. In Assignment 1 a scripted expert with stage timers gave wrong labels in the student's own states; a PPO teacher avoids this by construction, and intervention-style DAgger (the expert takes over and only its steps are labelled) is the fallback.
4. **Optional RL on GR00T itself (DPPO).** If DAgger plateaus below the teacher, fine-tune the DiT action head directly on the task reward in simulation. A flow head has no action likelihood for PPO, so this uses DPPO (Ren et al., 2025): the last denoising steps are made Gaussian and the PPO ratio is computed from them. As in Assignment 1, only the head's later layers are trained, the VLM stays frozen, the force penalty stays in the reward, and checkpoints are chosen on a validation set.
5. **Domain randomisation:**
   - bottle size, mass and friction;
   - holder pose (±10 × 15 cm), holder clearance (5–8 mm in training) and table height (±3 cm);
   - actuator gains (±20%) and hand speed;
   - control latency (0–60 ms) and tactile noise and bias;
   - camera pose (±1 cm, ±2°), lighting and textures, and distractor objects.

   Latency is randomised because of Assignment 1: a 40 ms delay cut the source policy from 92% to 44%, and the fine-tuned policy held 62%.
6. **Evaluation in simulation.** Six configurations, each over many seeds: C1 nominal, C2 holder pose shift, C3 physics shift (friction, mass, gains, +40 ms latency), C4 held-out bottles, C5 held-out 4 mm clearance, C6 visual shift. Metrics: M1 success; M2 wrist tracking error and bottle-axis error at insertion; M3 falls, drops, rim strikes above a force threshold and joint-limit hits; M4 completion time and control rates; M5 teleop hours, sim episodes and GPU hours; M6 failure categories (grasp miss, handover drop, slip in reorientation, jam at the rim, topple on release).

**Compute (planning estimate).** About 20 k fine-tuning steps on 4–8 H100-class GPUs (one to two days including DAgger rounds), plus about one GPU-day for the PPO teacher, and one to two more days if the optional DPPO step runs. Synthetic generation runs in parallel Isaac Lab environments.

## 5. Synthetic data generation strategy

| Source | Volume | What it contributes |
|---|---|---|
| Mimic-style generation from 20 sim teleop demos | ~5 k successful episodes | Isaac Lab Mimic (AutoData from Isaac Lab 3.1) splits each demo into object-relative segments (grasp, handover, upright, insert) and replays them for new bottle and holder poses. This needs task-space actions, which the SONIC teleop records. |
| PPO teacher rollouts with injected action noise | ~2 k episodes + DAgger labels | Recovery behaviour: the teacher's corrections from states off the demonstrated path, such as a loosened grip in the handover or a rim contact. |
| Visual augmentation (Cosmos-Transfer) | applied to rendered episodes | Photoreal variation of lighting, textures and backgrounds, closing the visual gap without changing the actions. |

**Generation details that matter for this task.**

- **Per-arm segments.** Each arm follows its own sequence of reference frames: the right hand works relative to the bottle's starting pose, and the left hand relative to the bottle at the moment it takes it, then relative to the holder. One shared frame per segment breaks the handover.
- **Source selection.** Hand commands are replayed as recorded, so a grip recorded on a thick bottle does not close on a thin one. Each new scene draws its source demo from the few seeds closest in bottle size.
- **Modest yield.** Open-loop replay often drops the bottle in the handover, so the attempt budget is several times the target count.

Replicated clean demos teach the nominal motion but not recovery, so the noisy teacher rollouts and the real recovery demos (§6) are in the mix from the start.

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

GR00T's measured call time with TensorRT is about 23–25 ms on H100 / RTX PRO 6000, 77 ms on Jetson AGX Thor and 149 ms on Orin, so an offboard GPU keeps the replan cycle well inside 400 ms. Chunking hides that latency; the 0–60 ms randomised delay covers network jitter. A watchdog switches SONIC to a hold-pose command if no fresh chunk arrives within 1 s.

**Safety limits** (enforced by the supervisor, independent of the learned policy):

- **Grip force:** commanded fingertip force capped at 15 N (the Revo2 is rated to about 50 N). Assignment 1 shows why the cap sits outside the policy: RL fine-tuning learned to stop slips by squeezing, and exceeded 15 N in 47% of episodes against 4% for the source. The PPO teacher's reward therefore also penalises force above the cap.
- **Joints:** joint and velocity limits at 80% of the hardware values.
- **Workspace:** a wrist box above the table, so the hands cannot reach the body or under the table.
- **Fall response:** tactile overload or SONIC fall detection triggers a damped stop.
- **Operator:** a hardware e-stop, with an operator present for all runs.

**Staged hardware validation.** Each gate must pass before the next stage. S0, the only check off hardware, runs the Isaac Lab policy in MuJoCo, a second physics engine with a different contact model: a policy that only works in Isaac Lab is exploiting its contact behaviour and would fail on the robot too. NVIDIA ships this check for SONIC, and the Revo2 MuJoCo model exists from Assignment 1. It tests physics and control, not vision.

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

- **Tactile gap.** Simulated contact forces are idealised; calibrated per-finger normal forces with randomised noise and bias limit the gap. If S2 shows it is not enough, touch is used only in the reflex.
- **Slow reaction of a chunked policy.** Chunks run blind between re-plans, delaying the response to a slip; the tactile reflex and shorter execution windows in contact phases mitigate it.

## Sources

\begingroup\footnotesize

- GR00T-WholeBodyControl / GEAR-SONIC: <https://github.com/NVlabs/GR00T-WholeBodyControl>. Docs and VLA workflow: <https://nvlabs.github.io/GR00T-WholeBodyControl/>. Model card: <https://huggingface.co/nvidia/GEAR-SONIC>. Paper: arXiv 2511.07820.
- Isaac-GR00T (N1.7, fine-tuning, embodiment tags, deployment latency): <https://github.com/NVIDIA/Isaac-GR00T>.
- Isaac Lab Mimic: <https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/features/imitation-learning/teleop_imitation.html>.
- GR00T-Dreams / Cosmos: <https://developer.nvidia.com/blog/enhance-robot-learning-with-synthetic-trajectory-data-generated-by-world-foundation-models/>.
- Revo2 Touch specifications (reseller data): <https://www.americansatellite.us/Brainco-Revo2touch-Revo-2-Touch.htm>.

\endgroup
