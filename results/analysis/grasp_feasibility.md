# Day 1 grasp feasibility and morphology findings

Reproduce: `OMP_NUM_THREADS=1 python scripts/grasp_feasibility.py {dex3 pinch | revo2 power | revo2 pinch}`
and `python scripts/fingertip_workspace.py`. Numbers are with vendor-derived actuation (Dex3 PD gains from Unitree; URDF torque and velocity limits enforced). Task object: the 24 cm `bar`, scripted right-hand
top-down grasp of its right end, then a 10 cm lift. Grid: wrist yaw {0, ±90°} × palm offset
dx {−4…+2 cm} × height above bar centre dz {3…9.5 cm} × 2 closure levels = 120 configurations.

| Hand / grasp | Configs lifting the bar > 5 cm | Best palm height above bar | Wrist yaw that works |
|---|---|---|---|
| Dex3, pre-grasp (thumb folded) → thumb–index pinch | 8 / 120 | 8.0 cm | 0° only |
| Revo2, open → power grasp (all fingers 60–90%) | 14 / 120 | 3.0–4.5 cm | 0° only |
| Revo2, Dex3-style pinch posture | 2/120 | — | — |

## Findings
1. **Both embodiments can do the task** (fixed-base G1, bar lying across the body), so the
   handover is a fair benchmark for both hands.
2. **Dex3's all-zero "open" posture is not a usable pre-grasp.** Its thumb points 12 cm down
   along the palm normal and hits the table first. A folded-thumb pre-grasp (found by a
   kinematic search) is required.
3. **Different grasp depth.** Fingertip workspace (`fingertip_workspace.png`): Dex3 fingertips
   reach 9.7 cm below the palm; Revo2 only 5.3–6.4 cm. Dex3 grasps with the palm 8–9.5 cm above
   the bar centre; Revo2 needs 3–4.5 cm.
   **Prediction for Stage B:** retargeting the Dex3 wrist pose with a fixed palm-frame offset
   leaves the Revo2 fingers about 4 cm short of the bar, so *grasp miss* (F2) should be the
   dominant failure unless the wrist retargeting compensates for finger length.
4. **Different finger kinematics.** Each Revo2 finger is a single 1-DoF curve (coupled
   distal joint), while each Dex3 finger covers a 2-D area. Fingertip-position retargeting
   cannot match arbitrary Dex3 fingertip targets; expect a residual tracking error even when
   the grasp succeeds.
5. **Grasp type does not transfer one-to-one.** The Dex3 pinch posture, mapped to Revo2, almost
   never lifts (1/120); Revo2 succeeds with a power grasp. This is the capability that
   fine-tuning (Stage C) has to recover.
