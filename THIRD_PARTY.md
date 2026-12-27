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

## Python packages (exact versions: `requirements.lock.txt`; licences read from the installed package metadata)

| Package | Version | Licence | Role |
|---|---|---|---|
| mujoco | 4.2.0 | Apache-2.0 | simulator |
| numpy | 2.2.6 | BSD-3-Clause | numerics |
| scipy | 1.17.1 | BSD-3-Clause | rotations, optimisation in retargeting |
| gymnasium | 1.2.3 | MIT | environment API |
| torch | 2.6.0 | BSD-3-Clause | source policy (BC/DAgger), distillation |
| stable-baselines3 | 2.7.1 | MIT | PPO residual |
| imageio (+ ffmpeg) | 2.39.0 | BSD-2-Clause (ffmpeg: LGPL/GPL, conda-forge build, not redistributed) | video writing |
| matplotlib | 3.11.2 | Matplotlib licence (PSF-based) | plots |
| PyYAML | 6.0.5 | MIT | configs |
| tqdm | 4.70.2 | MPL-2.0 AND MIT | progress bars |
| pytest | 9.2.0 | MIT | tests |
| mink, dex-retargeting, pandas, pyarrow, huggingface_hub | 1.5.0, 0.5.0, 3.1.2, 27.0.0, 2.8.0 | Apache-2.0, MIT, BSD-3-Clause, Apache-2.0, Apache-2.0 | installed by `environment.yml` but **not imported** by any code in this repository. They were candidates at the start; retargeting is our own (`policies/retarget.py`) |

## What this repository redistributes
- Our own code, configs, checkpoints, evaluation files and rendered videos.
- **No third-party source files or meshes.** `third_party/` and the generated MJCF in `assets/build/` are git-ignored and rebuilt by `make assets` from the pinned commits above. The videos show renders of the BSD-3-Clause Unitree meshes.
- `brainco_hand_service` has no licence file, so nothing from it is copied or redistributed; it is cited only as a reference for the real-robot control loop.

## Known issues found in upstream assets
- `g1_29dof_mode_15_brainco_hand.urdf`: left-hand `*_tip_joint` revolutes have `limit lower="1" upper="1"` (right hand: `0,0`). Kinematics are mirror-symmetric when both are welded at 0, so we treat it as a typo and weld them.
- Joint name inconsistency: left Revo2 links are suffixed `_Link`, right links `_link`, and right tip links have no suffix; the right thumb tip joint is `right_thumb_tip` (no `_joint`).
- Convex hulls of the URDF meshes interpenetrate at the default pose (thumb vs `wrist_pitch_link` and the Revo2 `base_link` housing), pushing the Revo2 thumb ~0.5 rad open. Fixed with explicit contact excludes (hand links ↔ wrist/housing bodies only).
- The two URDFs use different G1 body revisions: waist joint offsets (0.035/0.019 vs 0.044/0), torso mass (8.56 vs 6.78 kg) and hip torque limits (88 vs 139 Nm) differ. The shoulder position is the same. Both embodiments here use the `g1_29dof_with_hand.urdf` body, so Stage A vs B differ only in the hands.
