# Model card: `dex3_source_v1`

> **Superseded by `dex3_source_v2`** (DEVIATIONS.md L12–L13). Kept for the record; it expects the old 136-D observation and does not run in the current environment.

Frozen Stage 0 / Stage A source policy (see DEVIATIONS.md D1: no public Dex3 bimanual checkpoint exists, so it was built and released here, recruiter-approved).

| Field | Value |
|---|---|
| Name / version | `dex3_source_v1` |
| File | `checkpoints/experiments/dex3_source_v1.pt` (sha256 `22f77a5c4faec77b1d364ec711970f8164a2c92a0f5171fb0dd923c9c53ccbad`) |
| Source | this repository, commit `8f4dd0fea21c25dbfb9436763cd946162fb04fd9`, `scripts/train_source.py` (run from `8f4dd0f` plus two working-tree edits committed alongside this card: DART noise list `[0, 0.03, 0.06, 0.1]` and the `--device` flag; command `train_source.py --n0 1000 --n-dagger 500 --rounds 3 --epochs 60 --n-eval 300 --device cpu`) |
| Embodiment | Unitree G1_29DoF (fixed base) + dex3 |
| Control rate | 50 Hz policy, 500 Hz physics (MuJoCo) |
| Observation | 136-D proprioceptive + privileged object state (layout below) |
| Action | 26-D in [-1, 1]; per side: dpos(3) x MAX_DPOS, drot(3) x MAX_DROT, hand targets(7) in [-1,1] |
| Task | bimanual handover: right hand picks bar from stand, hands over to left, left places on target stand |
| Training distribution | objects ['bar', 'plank', 'rod', 'thick_rod']; object xy ±0.05 m, yaw [-0.52, 0.52] rad; target ±0.04 m; mass ×[0.5, 2.0]; friction [0.6, 1.2]; actuator gain ×[0.8, 1.2] |
| Method | BC + DAgger from privileged scripted expert (policies/expert.py); 1000 expert episodes (DART noise [0.0, 0.03, 0.06, 0.1]), 1 DAgger rounds × 500 episodes |
| Dataset | 498199 (obs, action) pairs, sha256 `67bfa95be156088b…` |
| Architecture | MLP 3 × 512, LayerNorm + SiLU, tanh output; observation normalisation stored in the checkpoint |
| Status | **frozen**: never updated by Stages B or C (Stage C trains a separate residual) |

## Training history

Checkpoint after DAgger round 1 of 3, selected by student success on held-out training-distribution seeds (900000-900299, disjoint from the eval-matrix seeds). Later rounds degraded (0.773, 0.340): the expert's labels depend on internal stage state (timers, retry counters) that is not in the observation, so labels on student-visited states become inconsistent.

| Round | Samples | Student success (train distribution) |
|---|---|---|
| 0 | 330045 | 0.873 |
| 1 | 498199 | 0.890 |
| 2 | 665684 | 0.773 |
| 3 | 835840 | 0.340 |

## Stage A evaluation (50 trials × 3 seeds per config)

| Config | Success | Grasp | Handover | Drop | Hand–hand contact | Fingertip err (mm) | Wrist err (mm) |
|---|---|---|---|---|---|---|---|
| C1_nominal | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 14.9 ± 0.0 | 7.9 ± 0.0 |
| C2_pose_shift | 0.94 ± 0.03 | 0.99 ± 0.01 | 0.95 ± 0.03 | 0.05 ± 0.02 | 0.00 ± 0.00 | 14.1 ± 0.2 | 8.1 ± 0.0 |
| C3_physics_shift | 0.89 ± 0.04 | 1.00 ± 0.00 | 0.89 ± 0.04 | 0.11 ± 0.04 | 0.00 ± 0.00 | 14.4 ± 0.1 | 8.1 ± 0.1 |
| C4_heldout_object | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.01 | 1.00 ± 0.00 | 0.21 ± 0.02 | 14.8 ± 0.0 | 8.7 ± 0.1 |
| C5_heldout_pose | 0.63 ± 0.01 | 0.93 ± 0.02 | 0.64 ± 0.00 | 0.29 ± 0.02 | 0.00 ± 0.00 | 12.0 ± 0.1 | 12.4 ± 0.3 |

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

- C4 (held-out capsule): the policy grasps and lifts the capsule in every trial but drops it at the handover (106/150 during both-hold, 42 at the right-hand release); the teacher gets 66.7% there. A state-based BC policy does not generalise this handover to an unseen shape.

- Privileged object state (pose and velocity); hardware needs a pose estimator.
- Learned from a scripted teacher (89.6% over the training distribution); it inherits the teacher's grasp strategy and failures.
- Fixed-base robot; simulation only.
