# Model card: `dex3_source_v2`

> **Superseded by `dex3_source_v3`** (DEVIATIONS.md L12–L15). Its numbers predate the controller and determinism fixes (L14).

Frozen Stage 0 / Stage A source policy (see DEVIATIONS.md D1: no public Dex3 bimanual checkpoint exists, so it was built and released here, recruiter-approved).

| Field | Value |
|---|---|
| Name / version | `dex3_source_v2` |
| File | `checkpoints/experiments/dex3_source_v2.pt` (sha256 `6f93c36764804794eadb72661e7a353d963a3e0290140c55b7c9ded701162e47`) |
| Source | this repository, commit `206e38a4afce72b42c42a7e438781712155d33f8 + working-tree changes (size randomisation, phase clock, expert label fix), released in the commit that adds this checkpoint`, `scripts/train_source.py` |
| Embodiment | Unitree G1_29DoF (fixed base) + dex3 |
| Control rate | 50 Hz policy, 500 Hz physics (MuJoCo) |
| Observation | 137-D proprioceptive + privileged object state (layout below) |
| Action | 26-D in [-1, 1]; per side: dpos(3) x MAX_DPOS, drot(3) x MAX_DROT, hand targets(7) in [-1,1] |
| Task | bimanual handover: right hand picks bar from stand, hands over to left, left places on target stand |
| Training distribution | objects ['bar', 'plank', 'rod', 'thick_rod']; object xy ±0.05 m, yaw [-0.52, 0.52] rad; target ±0.04 m; mass ×[0.5, 2.0]; friction [0.6, 1.2]; actuator gain ×[0.8, 1.2] |
| Method | BC on DART-noised expert demonstrations (policies/expert.py); DAgger rounds 1-3 trained and evaluated but not selected (they degrade, see DEVIATIONS.md L12); 1000 expert episodes (DART noise [0.0, 0.03, 0.06, 0.1]), 3 DAgger rounds × 500 episodes |
| Dataset | 321147 (obs, action) pairs, sha256 `c8d5674129e9a090…` |
| Architecture | MLP 3 × 512, LayerNorm + SiLU, tanh output; observation normalisation stored in the checkpoint |
| Status | **frozen**: never updated by Stages B or C (Stage C trains a separate residual) |

## Training history

| Round | Samples | Student success (train distribution) |
|---|---|---|
| 0 | 321147 | 0.870 |
| 1 | 485312 | 0.440 |
| 2 | 657747 | 0.127 |
| 3 | 872201 | 0.157 |

## Stage A evaluation (50 trials × 3 seeds per config)

| Config | Success | Grasp | Handover | Drop | Hand–hand contact | Fingertip err (mm) | Wrist err (mm) |
|---|---|---|---|---|---|---|---|
| C1_nominal | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 14.5 ± 0.0 | 7.7 ± 0.0 |
| C2_pose_shift | 0.91 ± 0.04 | 1.00 ± 0.00 | 0.92 ± 0.04 | 0.09 ± 0.05 | 0.00 ± 0.00 | 13.5 ± 0.2 | 8.4 ± 0.1 |
| C3_physics_shift | 0.91 ± 0.05 | 1.00 ± 0.00 | 0.92 ± 0.06 | 0.06 ± 0.04 | 0.00 ± 0.00 | 14.2 ± 0.1 | 8.0 ± 0.1 |
| C4_heldout_object | 0.82 ± 0.02 | 1.00 ± 0.00 | 0.84 ± 0.02 | 0.18 ± 0.02 | 0.00 ± 0.00 | 15.5 ± 0.0 | 8.1 ± 0.0 |
| C5_heldout_pose | 0.57 ± 0.02 | 0.84 ± 0.03 | 0.59 ± 0.02 | 0.25 ± 0.02 | 0.01 ± 0.01 | 9.4 ± 0.4 | 9.1 ± 0.2 |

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
