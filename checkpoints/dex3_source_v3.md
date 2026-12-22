# Model card: `dex3_source_v3`

Frozen Stage 0 / Stage A source policy (see DEVIATIONS.md D1: no public Dex3 bimanual checkpoint exists, so it was built and released here, recruiter-approved).

| Field | Value |
|---|---|
| Name / version | `dex3_source_v3` |
| File | `checkpoints/dex3_source_v3.pt` (sha256 `8d574a311e594d79b0fb7fd5bb88cb8cc09633e6d4c3a277701a37b56d3d2cfa`) |
| Source | this repository, commit `aec1bba808498d6fe31eeb18146b692ea6fbc2a4 + working-tree changes released in the commit that adds this checkpoint`, `scripts/train_source.py` |
| Embodiment | Unitree G1_29DoF (fixed base) + dex3 |
| Control rate | 50 Hz policy, 500 Hz physics (MuJoCo) |
| Observation | 137-D proprioceptive + privileged object state (layout below) |
| Action | 26-D in [-1, 1]; per side: dpos(3) x MAX_DPOS, drot(3) x MAX_DROT, hand targets(7) in [-1,1] |
| Task | bimanual handover: right hand picks bar from stand, hands over to left, left places on target stand |
| Training distribution | objects ['bar', 'plank', 'rod', 'thick_rod']; object xy ±0.05 m, yaw [-0.52, 0.52] rad; target ±0.04 m; mass ×[0.5, 2.0]; friction [0.6, 1.2]; actuator gain ×[0.8, 1.2] |
| Method | BC on DART-noised expert demonstrations + intervention-style DAgger (student drives, expert takes over, only expert-driven steps of successful episodes kept); policy ignores arm joint positions/velocities (obs mask); see DEVIATIONS.md L12-L15; 1000 expert episodes (DART noise [0.0, 0.03, 0.06, 0.1]), 3 DAgger rounds × 800 episodes |
| Dataset | 426686 (obs, action) pairs, sha256 `873ac9d593976ea8…` |
| Architecture | MLP 3 × 512, LayerNorm + SiLU, tanh output; observation normalisation stored in the checkpoint |
| Status | **frozen**: never updated by Stages B or C (Stage C trains a separate residual) |

## Training history

| Round | Samples | Student success (train distribution) |
|---|---|---|
| 0 | 321666 | 0.903 |
| 1 | 426686 | 0.960 |
| 2 | 540348 | 0.943 |
| 3 | 653238 | 0.947 |

## Stage A evaluation (50 trials × 3 seeds per config)

| Config | Success | Grasp | Handover | Drop | Hand–hand contact | Fingertip err (mm) | Wrist err (mm) |
|---|---|---|---|---|---|---|---|
| C1_nominal | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 16.9 ± 0.1 | 7.8 ± 0.0 |
| C2_pose_shift | 0.97 ± 0.02 | 1.00 ± 0.00 | 0.97 ± 0.02 | 0.03 ± 0.02 | 0.00 ± 0.00 | 15.9 ± 0.2 | 8.3 ± 0.2 |
| C3_physics_shift | 0.98 ± 0.02 | 1.00 ± 0.00 | 0.98 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 16.3 ± 0.0 | 8.1 ± 0.0 |
| C4_heldout_object | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 17.8 ± 0.1 | 8.0 ± 0.0 |
| C5_heldout_pose | 0.93 ± 0.02 | 0.98 ± 0.02 | 0.93 ± 0.02 | 0.06 ± 0.02 | 0.00 ± 0.00 | 14.4 ± 0.1 | 9.1 ± 0.2 |

## Observation layout

| Side | Block | Dim |
|---|---|---|
| right, left | arm q | 7 |
| right, left | 0.1 x arm qd | 7 |
| right, left | hand q | 7 |
| right, left | palm pos | 3 |
| right, left | palm R[:, :2] | 6 |
| right, left | 10 x (palm target - palm) | 3 |
| right, left | palm target rotation error | 3 |
| right, left | fingertips in palm frame (3) | 9 |
| right, left | tanh(touch) | 3 |
| right, left | object pos in palm frame | 3 |
| — | object pos, R[:, :2], 0.1 x velocity | 3 + 6 + 6 |
| — | target (x, y, z), handover point | 6 |
| — | holding right, holding left, object on support | 3 |
| — | 10 x object half-extents | 3 |
| — | phase one-hot | 7 |

## Limitations

- Privileged object state (pose and velocity); hardware needs a pose estimator.
- Learned from a scripted teacher (89.6% over the training distribution); it inherits the teacher's grasp strategy and failures.
- Fixed-base robot; simulation only.
