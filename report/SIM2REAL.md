# Sim-to-real deployment plan: G1_29DoF + BrainCo Revo2 Touch

Scope: deploying the Stage C system (the fine-tuned DiT policy `checkpoints/revo2_dit_dppo_tdit/policy.pt` + the fixed DiT translator `configs/translator_dit.json`) on a real
fixed-base or supported G1 with Revo2 hands. Nothing here has been run on hardware. Every risk is ranked
by what the simulation measured, not by intuition (`results/ROBUSTNESS.md`).

## 1. Ranked risks, from the measurements

| Rank | Risk | Evidence in simulation | Consequence for deployment |
|---|---|---|---|
| 1 | **End-to-end latency and inference time** | Released Stage C (seed 0), mean of C1/C2/C5, 88% unperturbed. +20 ms: 85% (A 55%). +40 ms: **62%** (A 44%). One DiT network call takes 14 ms on a GPU and about 50 ms on one CPU core. | Measure the real latency first (§3). Run the network on a GPU or compute each chunk asynchronously. If the delay exceeds 20 ms, fine-tune the same layers again with latency randomisation before going further. |
| 2 | **Object pose from perception** | The policy uses the simulator's object pose. 5 mm per-step noise: 89%. **1 cm constant bias: 85%** (A 79%). | Bias matters more than noise. Calibrate camera-to-base extrinsics to well under 1 cm (§2). |
| 3 | **Hand model mismatch** | Revo2 dynamics come from the official URDF with PD gains we chose; tendon/linkage friction, backlash and real force limits are not modelled. | Identify the finger position response on the bench (§5 stage 1) and refit the simulated PD gains before any fine-tuning. |
| 4 | **Contact and grip forces** | Median peak contact force 14.7 N; **episodes above 15 N: 47%** (source on Dex3: 4%); drops 6.1%. Stage C learned to squeeze harder to stop the Revo2 grip slipping. The thin rod (1 cm radius) reaches 40%. | Cap grip force outside the network (§4). If the cap trips often on the bench, add a force penalty to the reward and fine-tune again. Start with objects inside the training family; add thin objects only after the bench stages. |
| 5 | **Workspace edges** | Object closer to the body than the training range: 54% (A 74%); farther: 65% (A 40%). | Constrain the real object placement to the validated region (§4). |

## 2. Calibration

| Item | Method | Acceptance |
|---|---|---|
| Revo2 finger zero and range | Command 0 and 1 (normalised, as `brainco_hand_service` expects) per joint; record the encoder; map to the URDF joint range used in `assets/` | Joint error < 2° over 10 cycles |
| Thumb/finger couplings | Compare measured distal angles with the MJCF equality constraints (mimic joints) | Fingertip position within 5 mm of the model at 5 postures |
| Hand mount on the wrist | Measure the Revo2 base relative to `*_wrist_yaw_link` (CAD + touch-probe or mocap) | < 2 mm, < 1°; this transform sets the grasp frame |
| Grasp frame and palm depth offset | Re-run `scripts/calibrate_dex3_hold.py --ckpt checkpoints/dex3_source_dit.pt --out configs/dex3_hold_frame_dit.json` only if the mount transform changes; it uses Dex3 simulation rollouts, so no real Dex3 data is needed | — |
| Camera extrinsics and object pose | Mocap markers or AprilTags on the objects for the first stages; later an RGB-D pose estimator. Hand–eye calibration against the G1 base frame | Static bias < 5 mm (a 1 cm bias cost Stage C 3 points) |
| Tactile channels | The real Revo2 touch readings differ in units and saturation from the simulated touch sensors. Fit a monotone map from real readings to the simulated `tanh(touch)` range on known loads | Contact / no-contact agreement > 95% on a calibration set |
| Arm joints | Unitree factory zero; verify with IK reach tests to fixed targets | End-effector error < 5 mm |

## 3. Control rates and latency

| Loop | Rate | Path |
|---|---|---|
| Policy (fine-tuned DiT + translators) | 50 Hz (20 ms period). One network call per 8-step chunk: 14 ms on a GPU, about 50 ms on one CPU core; the translators add about 1.3 ms per step. The next chunk is computed while the current one (160 ms) executes | onboard GPU or tethered PC |
| Arm | IK at 50 Hz → joint targets to the G1 low-level PD loop (`unitree_sdk2`, DDS) at a few hundred Hz, matching the 500 Hz simulated PD | DDS |
| Hands | `brainco_hand_service`: Modbus over USB serial at 460,800 baud, a **100 Hz** loop, normalised position and speed commands, published as DDS topics `rt/brainco/{left,right}/{cmd,state}` | DDS ↔ serial |

**Latency budget.** Simulation has 0 ms of transport delay. The real chain adds: perception (camera exposure + pose estimate, often 20–50 ms), DDS, the 100 Hz hand loop (up to 10 ms) and actuator response.

**Procedure:**
1. Timestamp every message.
2. Measure the delay from a commanded finger step to the encoder response, and from object motion to the pose estimate.
3. If the total is ≤ 20 ms: proceed; the simulated margin holds (85%).
4. If it is 20–40 ms: fine-tune the same layers again with action and observation delays sampled from the measured distribution. This is the same pipeline (`scripts/finetune_dit_dppo.py` + the `_latency` wrapper already used for the stress tests).
5. If it is > 40 ms: reduce perception latency first (higher frame rate, predictive filtering of the object pose). The source policy itself is not latency-robust (44% at +40 ms).

## 4. Safety limits (enforced outside the network)

- **Command bounds.**
  - Palm motion ≤ 1 cm and 0.08 rad per 20 ms step (`MAX_DPOS`, `MAX_DROT`, as in simulation).
  - Joint position, velocity and torque clamps from the URDF limits, with a 10% margin.
- **Workspace box.** Palm targets clipped to the table region. The object must be placed inside the validated region (x 0.27–0.37 m, y −0.15..−0.05 m, yaw ±30°) until the edges are validated.
- **Contact force.** The simulated excess-force threshold is 15 N. On hardware, use finger current (`tau_est` in the hand service) and touch as a proxy: open the fingers if it stays above the calibrated 15 N level for > 100 ms.
- **Hand–hand and hand–table contact.** Stop if the touch channels report contact while the phase does not expect it (Stage C touches the table in 17.6% of simulated episodes, so this check needs a duration threshold set on the bench).
- **Watchdogs.**
  - Hold the last safe pose and open the hands if any input is stale (> 2 control periods) or the policy throws.
  - A hardware e-stop is always within reach. Use a torque-limited arm mode, where the controller offers one, for every stage before stage 5.
- **Dwell times.** Keep the minimum dwell between handover phases that the source inherited (completion is 3.9 s in simulation; do not speed up before stage 4 passes).

## 5. Staged validation, with go/no-go gates

Each stage runs a fixed number of trials and logs the same metrics as simulation (M1–M6 where they apply).

| Stage | Setup | Pass criterion (go) | Stop criterion (no-go) |
|---|---|---|---|
| 1. Hands on the bench | Replay retargeted finger trajectories from simulation episodes, open loop | Finger tracking error within 1.5× of simulation (fingertip ≈ 22 mm against the retargeted targets); no overheating; measured latency known | Systematic offset > 5 mm after calibration |
| 2. Arms in the air, no object | Run the full policy on a recorded object pose (static) | Palm trajectories within 1 cm of the simulated ones; no joint or velocity clamp triggered | Any clamp or watchdog trigger |
| 3. Single-hand grasp and lift | Right hand only, training objects, nominal pose | ≥ 90% grasp over 20 trials; peak force below the cap | Drop rate > 20% or any force-cap event |
| 4. Handover, soft object | Foam bar of training size; full task | ≥ 80% over 20 trials; no hand–hand collision | Any unintended collision |
| 5. Evaluation set | Training objects at C1/C2 poses, then held-out object and pose | Report M1–M6 with Wilson intervals, as in simulation | — |

## 6. What would be re-trained, and what would not

- **Frozen throughout:** the translators and the policy's encoder and blocks 0–1. The grasp frame is recomputed only if the mount transform changes.
- **Re-trained if needed, in simulation:** the same fine-tuned layers (blocks 2–3 and the output layers), with domain randomisation fitted to the stage 1–2 measurements (latency, finger PD response, friction, perception bias), as one DPPO run with the same recipe.
- **Real data:** none is needed to start. If stage 4 fails, collect 20–50 teleoperated handovers and use them only to fit the simulation parameters, not to train the policy, so that the A/B/C attribution stays clean.
