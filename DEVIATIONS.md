# Deviations from the assignment, and limitations

Submission checklist item: *"Limitations and any deviations from the assignment are stated
explicitly."* Kept up to date as the work proceeds; summarised in the final report.

## Deviations
| # | Assignment says | What we do | Why | Approved / justified by |
|---|---|---|---|---|
| D1 | Begin with a **named pretrained checkpoint** (Overview, "Standard policy") | No public Dex3 bimanual-handover checkpoint exists (only real-world G1_Dex3 LeRobot datasets, and GR00T G1 checkpoints that are single-arm, vision-based and 3B params). We build a Dex3 source policy in sim (Stage 0), release it versioned, and **freeze it** for every retargeting and fine-tuning step. | Closest reproducible equivalent | Assignment clause "If a named checkpoint is unavailable or incompatible, document the limitation and use the closest reproducible public equivalent"; **recruiter approved on 2026-12-21** |
| D2 | Example task: right hand grasps "an object", hands it over | Objects are **24 cm bars lying across the body** (4 train shapes + held-out capsule). Each hand grasps one end. | Upright ~10 cm objects left no room for two 6–7 cm-wide hands | Assignment allows a different bimanual task "if it better exposes embodiment-transfer quality"; the task itself is unchanged |
| D3 | — | **Fixed base** (pelvis welded), legs and waist held by stiff PD | Isolates hand and upper-body transfer | Explicitly allowed ("may use a fixed base") |
| D4 | — | Bars rest on a 4 cm **cradle stand** under their middle (source) and are placed on a matching stand at the target (lips 6 mm high along the long edges) | On the bare table neither hand can wrap a 3–4 cm bar (the fingers need to pass below its centre line); lips stop released cylinders rolling off | Task design choice; same for every stage |

## Modelling assumptions and limitations
| # | Item | Detail |
|---|---|---|
| L1 | Revo2 **Touch** vs Basic | Unitree's G1+BrainCo URDF does not state the variant. The kinematics, inertials and limits are shared by Touch and Basic; the Touch fingertip tactile sensors are modelled as MuJoCo `touch` sensors (normal force summed over a 12 mm fingertip sphere), not as a taxel array. |
| L2 | Hand replacement | Done by us (`scripts/build_assets.py`): Dex3 subtrees deleted at `*_wrist_yaw_link`, Revo2 subtrees grafted with Unitree's mount transform. Verified against Unitree's combined model: sites agree to < 0.1 mm, masses and inertias identical (`tests/test_assets.py`). |
| L3 | Revo2 servo gains | Not published. Modelled as a stiff joint position servo (kp 2.0, kd 0.05) with URDF torque limits (±0.5–2 Nm) and URDF velocity limits (2.27–2.62 rad/s) enforced as a target rate limit. Dex3 uses Unitree's real gains (kp 1.5, kd 0.2, from xr_teleoperate). |
| L4 | Control rate | Policy runs at 50 Hz with 500 Hz physics; the real hands accept commands at 100 Hz (Unitree code). The sim-to-real plan covers the rate change. |
| L5 | Arm gravity compensation | Ideal gravity compensation on the arm subtrees (`gravcomp`), standing in for the real low-level controller's feed-forward term. |
| L6 | Collision geometry | Hand collision geometry is fitted primitives (capsules on finger links, a box on the palm, spheres on short links), produced by one procedure for both hands (`scripts/build_assets.py`, fit log in `assets/build/g1_*.json`). Convex hulls of the URDF meshes fill concave finger pads and gave flickering edge contacts. Visual meshes are unchanged. The Revo2 `*_tip` links are 0.5 mm marker meshes with no collision. Hand↔wrist/housing contacts are excluded (overlapping at rest); finger↔finger, hand↔hand and hand↔object/table contacts stay active. |
| L7 | Upstream asset issues | Typo in the left Revo2 tip-joint limits, inconsistent link naming, and two G1 body revisions across the two URDFs. See `THIRD_PARTY.md`. |
| L8 | State-based policy | The policy observes privileged object state (pose, velocity) rather than images. On hardware this needs an object-pose estimator (sim-to-real plan). |
| L9 | Balance metric (M3) | With a fixed base, falls cannot happen. M3 reports undesired contacts, drops and excessive force instead. |
| L10 | Teacher | Stage 0 demonstrations come from a privileged scripted expert (`policies/expert.py`): an aperture grasp along precomputed posture chains, per-object grasp parameters. It succeeds 89.6% over the training distribution (`results/expert_train_eval.json`); its failures (mostly thick-rod handovers) bound what the BC student can learn. |
| L11 | Held-out pose (C5) | The first C5 (yaw +35 to +45°) was replaced before any policy was evaluated: the right arm cannot reach that palm yaw (expert 31% at +35 to +40°), so it measured reachability, not generalisation. C5 is now position outside the training box combined with yaw −35 to −30° (expert 75%). |
