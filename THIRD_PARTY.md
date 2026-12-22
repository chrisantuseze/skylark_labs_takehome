# Third-party components

Every external repository, model, and dataset used, with version and license.
`scripts/fetch_third_party.sh` clones these exact commits into `third_party/` (git-ignored).

| Component | URL | Commit / version | License | Used for | Modifications |
|---|---|---|---|---|---|
| unitree_ros | https://github.com/unitreerobotics/unitree_ros | `743b282fe037feace1e4a4b7e3439fbbdb16c4b6` | BSD-3-Clause | G1_29DoF + Dex3-1 URDF (`robots/g1_description/g1_29dof_with_hand.urdf`), G1_29DoF + BrainCo Revo2 URDF (`robots/g1_with_brainco_hand/g1_29dof_mode_15_brainco_hand.urdf`), meshes | None to the files. At build time (`scripts/build_assets.py`): **Revo2 hands grafted onto the Dex3 model's G1 body** (Dex3 hand subtrees deleted at `*_wrist_yaw_link`), mimic→equality constraints, zero-range tip joints welded, PD actuators, sites/touch sensors, hand↔wrist contact excludes, arm gravity compensation |
| xr_teleoperate | https://github.com/unitreerobotics/xr_teleoperate | `7e5026e4732cf166bcd1210d7958a75575d5fc95` | Apache-2.0 | Reference for hand control rates/gains, BrainCo retargeting config (`assets/brainco_hand/brainco.yml`) | Reference only |
| brainco_hand_service | https://github.com/unitreerobotics/brainco_hand_service | `d71996b6999edb2f838a3dca3d9621429a2ef966` | No license file in repo | Reference for the Revo2 real-robot control loop (100 Hz serial↔DDS); sim-to-real plan | Reference only, no code copied |
| unitree_mujoco | https://github.com/unitreerobotics/unitree_mujoco | `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d` | BSD-3-Clause | Reference G1 MJCF parameters | Reference only |
| mujoco_menagerie | https://github.com/google-deepmind/mujoco_menagerie | `c78175e250ba36b0c131b8886bdce64eb77bb22a` | Per-model (unitree_g1: BSD-3-Clause, Unitree) | Reference G1 MJCF (contact/actuator tuning) | Reference only |
| MuJoCo | https://github.com/google-deepmind/mujoco | see `environment.yml` | Apache-2.0 | Simulator | — |

## Known issues found in upstream assets
- `g1_29dof_mode_15_brainco_hand.urdf`: left-hand `*_tip_joint` revolutes have `limit lower="1" upper="1"` (right hand: `0,0`). Kinematics are mirror-symmetric when both are welded at 0, so we treat it as a typo and weld them.
- Joint name inconsistency: left Revo2 links are suffixed `_Link`, right links `_link`, and right tip links have no suffix; the right thumb tip joint is `right_thumb_tip` (no `_joint`).
- Convex hulls of the URDF meshes interpenetrate at the default pose (thumb vs `wrist_pitch_link` and the Revo2 `base_link` housing), pushing the Revo2 thumb ~0.5 rad open. Fixed with explicit contact excludes (hand links ↔ wrist/housing bodies only).
- The two URDFs use different G1 body revisions: waist joint offsets (0.035/0.019 vs 0.044/0), torso mass (8.56 vs 6.78 kg) and hip torque limits (88 vs 139 Nm) differ. The shoulder position is the same. Both embodiments here use the `g1_29dof_with_hand.urdf` body, so Stage A vs B differ only in the hands.
