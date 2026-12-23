# Sim-to-real deployment plan: G1_29DoF + BrainCo Revo2 Touch

Scope: deploying the Stage C system (frozen Dex3 source + retargeting + the released residual network, `checkpoints/revo2_gf_ppo_s0`) on a real
fixed-base or supported G1 with Revo2 hands. Nothing here has been run on hardware. Every risk is ranked
by what the simulation measured, not by intuition (`results/ROBUSTNESS.md`).

## 1. Ranked risks, from the measurements

| Rank | Risk | Evidence in simulation | Consequence for deployment |
|---|---|---|---|
| 1 | **End-to-end latency** | Released Stage C (seed 0), mean of C1/C2/C5, 95% unperturbed. +20 ms: 92% (A 92%). +40 ms: **72%** (A 9%). The source policy is latency-fragile, and Stage C inherits that. | Measure the real latency first (§3). If it exceeds 20 ms, retrain the residual with latency randomisation before going further. |
| 2 | **Object pose from perception** | The policy uses the simulator's object pose. 5 mm per-step noise: 91%. **1 cm constant bias: 81%** (A 74%). | Bias matters more than noise. Calibrate camera-to-base extrinsics to well under 1 cm (§2). |
| 3 | **Hand model mismatch** | Revo2 dynamics come from the official URDF with PD gains we chose; tendon/linkage friction, backlash and real force limits are not modelled. | Identify the finger position response on the bench (§5 stage 1) and refit the simulated PD gains before any fine-tuning. |
| 4 | **Contact and grip forces** | Median peak contact force 9.4 N; episodes above 15 N: 0.7%; drops 1.5%. The thin rod (1 cm radius) is seed-dependent: 100% for seed 0, 41–67% for seeds 1–2. | Start with objects inside the training family; cap grip force (§4); add thin objects only after the bench stages. |
| 5 | **Workspace edges** | Object closer to the body than the training range: 59% (A 77%); farther: 75% (A 54%). | Constrain the real object placement to the validated region (§4). |

## 2. Calibration

| Item | Method | Acceptance |
|---|---|---|
| Revo2 finger zero and range | Command 0 and 1 (normalised, as `brainco_hand_service` expects) per joint; record the encoder; map to the URDF joint range used in `assets/` | Joint error < 2° over 10 cycles |
| Thumb/finger couplings | Compare measured distal angles with the MJCF equality constraints (mimic joints) | Fingertip position within 5 mm of the model at 5 postures |
| Hand mount on the wrist | Measure the Revo2 base relative to `*_wrist_yaw_link` (CAD + touch-probe or mocap) | < 2 mm, < 1°; this transform sets the grasp frame |
| Grasp frame | Re-run `scripts/calibrate_dex3_hold.py` only if the mount transform changes; it uses Dex3 simulation rollouts, so no real Dex3 data is needed | — |
| Camera extrinsics and object pose | Mocap markers or AprilTags on the objects for the first stages; later an RGB-D pose estimator. Hand–eye calibration against the G1 base frame | Static bias < 5 mm (a 1 cm bias cost Stage C 14 points) |
| Tactile channels | The real Revo2 touch readings differ in units and saturation from the simulated touch sensors. Fit a monotone map from real readings to the simulated `tanh(touch)` range on known loads | Contact / no-contact agreement > 95% on a calibration set |
| Arm joints | Unitree factory zero; verify with IK reach tests to fixed targets | End-effector error < 5 mm |

## 3. Control rates and latency

| Loop | Rate | Path |
|---|---|---|
| Policy (source + retargeting + residual) | 50 Hz (20 ms period); measured compute 2.9 ms on one CPU thread (source + retargeting + residual) | onboard or tethered PC |
| Arm | IK at 50 Hz → joint targets to the G1 low-level PD loop (`unitree_sdk2`, DDS) at a few hundred Hz, matching the 500 Hz simulated PD | DDS |
| Hands | `brainco_hand_service`: Modbus over USB serial at 460,800 baud, a **100 Hz** loop, normalised position and speed commands, published as DDS topics `rt/brainco/{left,right}/{cmd,state}` | DDS ↔ serial |

**Latency budget.** Simulation has 0 ms of transport delay. The real chain adds: perception (camera exposure + pose estimate, often 20–50 ms), DDS, the 100 Hz hand loop (up to 10 ms) and actuator response.

**Procedure:**
1. Timestamp every message.
2. Measure the delay from a commanded finger step to the encoder response, and from object motion to the pose estimate.
3. If the total is ≤ 20 ms: proceed; the simulated margin holds (92%).
4. If it is 20–40 ms: retrain the residual (not the source) with action and observation delays sampled from the measured distribution. This is the same pipeline (`scripts/train_residual.py` + the `_latency` wrapper already used for the stress tests).
5. If it is > 40 ms: reduce perception latency first (higher frame rate, predictive filtering of the object pose). The source policy itself is not latency-robust.

## 4. Safety limits (enforced outside the network)

- **Command bounds.**
  - Palm motion ≤ 1 cm and 0.08 rad per 20 ms step (`MAX_DPOS`, `MAX_DROT`, as in simulation).
  - Residual magnitude is already bounded by construction (×0.3 palm, ×0.5 fingers).
  - Joint position, velocity and torque clamps from the URDF limits, with a 10% margin.
- **Workspace box.** Palm targets clipped to the table region. The object must be placed inside the validated region (x 0.27–0.37 m, y −0.15..−0.05 m, yaw ±30°) until the edges are validated.
- **Contact force.** The simulated excess-force threshold is 15 N. On hardware, use finger current (`tau_est` in the hand service) and touch as a proxy: open the fingers if it stays above the calibrated 15 N level for > 100 ms.
- **Hand–hand and hand–table contact.** Stop if the touch channels report contact while the phase does not expect it (the simulator reports 2.1% hand–table contact episodes).
- **Watchdogs.**
  - Hold the last safe pose and open the hands if any input is stale (> 2 control periods) or the policy throws.
  - A hardware e-stop is always within reach. Use a torque-limited arm mode, where the controller offers one, for every stage before stage 5.
- **Dwell times.** Keep the minimum dwell between handover phases that the source inherited (completion is 1.7 s in simulation; do not speed up before stage 4 passes).

## 5. Staged validation, with go/no-go gates

Each stage runs a fixed number of trials and logs the same metrics as simulation (M1–M6 where they apply).

| Stage | Setup | Pass criterion (go) | Stop criterion (no-go) |
|---|---|---|---|
| 1. Hands on the bench | Replay retargeted finger trajectories from simulation episodes, open loop | Finger tracking error within 1.5× of simulation (fingertip ≈ 32 mm against the retargeted targets); no overheating; measured latency known | Systematic offset > 5 mm after calibration |
| 2. Arms in the air, no object | Run the full policy on a recorded object pose (static) | Palm trajectories within 1 cm of the simulated ones; no joint or velocity clamp triggered | Any clamp or watchdog trigger |
| 3. Single-hand grasp and lift | Right hand only, training objects, nominal pose | ≥ 90% grasp over 20 trials; peak force below the cap | Drop rate > 20% or any force-cap event |
| 4. Handover, soft object | Foam bar of training size; full task | ≥ 80% over 20 trials; no hand–hand collision | Any unintended collision |
| 5. Evaluation set | Training objects at C1/C2 poses, then held-out object and pose | Report M1–M6 with Wilson intervals, as in simulation | — |

## 6. What would be re-trained, and what would not

- **Frozen throughout:** the Dex3 source network and the retargeting maps. The grasp frame is recomputed only if the mount transform changes.
- **Re-trained if needed, in simulation:** the residual, with domain randomisation fitted to the stage 1–2 measurements (latency, finger PD response, friction, perception bias), as one PPO run with the same recipe.
- **Real data:** none is needed to start. If stage 4 fails, collect 20–50 teleoperated handovers and use them only to fit the simulation parameters, not to train the policy, so that the A/B/C attribution stays clean.
