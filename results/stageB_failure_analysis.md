# Stage B: Dex3 source policy on Revo2 through retargeting only (no fine-tuning)

Source: `checkpoints/dex3_source_v3.pt` (frozen; Stage A: C1 100%, C2 97.3%, C3 98.0%, C4 100%, C5 93.3%).
Retargeting layer: `policies/retarget.py`; correspondence: `configs/correspondence.yaml`.
Evaluation: the same matrix, seeds and metrics as Stage A (C1–C5 × 50 trials × 3 seeds = 750 episodes per variant).
Raw results: `results/eval/stageB_*.json`. Failure modes: `scripts/failure_analysis.py`, which writes `results/failures_stageB.{md,json}`.

## Variants

| Variant | Palm (grasp frame) | Hand joints (forward map) | Hand state shown to the policy (inverse map) |
|---|---|---|---|
| `naive` | identity | per-joint linear map over normalised ranges, by joint name | inverse linear map |
| `opt` | virtual Dex3 palm 1 cm above the Revo2 palm (aperture-grasp depths 8.5 vs 7.5 cm) | fingertip-position least squares (thumb ×2, index, middle) plus thumb→finger vectors; ring and pinky follow the middle finger | least squares of Dex3 fingertips onto the measured Revo2 fingertips |
| `opt_tuck` | same | same, ring and pinky stay open | same |
| `chain` | same | grasp synergy: progress along the Dex3 aperture chain → the Revo2 chain posture at the same progress | inverse chain map |
| `chain_contact` | same | same | same, but while the Revo2 hand holds the object the policy is shown a closed Dex3 hand |

The aperture chains (`configs/grasp_postures.json`) are each hand's own pre-computed closing synergy, from an 8 cm to a 0.5 cm thumb–finger aperture, derived from kinematics only.

## Result: 0% success for every variant

Rates are over all 750 episodes.

| Variant | success | right hand touched | right hand held | object rose > 3 cm | reached lift phase | hand–table contact | hand–hand contact | median closest tips–object (mm) | fingertip err (mm) | wrist err (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| naive | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 152 | 32.5 | 3.0 |
| opt | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 111 | 16.5 | 4.1 |
| opt_tuck | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 106 | 15.7 | 4.0 |
| chain | 0.00 | 0.98 | 0.85 | 0.17 | 0.16 | 0.43 | 0.01 | 68 | 18.1 | 8.4 |
| chain_contact | 0.00 | 0.98 | 0.85 | 0.23 | 0.23 | 0.70 | 0.00 | 68 | 19.6 | 8.6 |

Failure modes (F1 approach/reach, F2 grasp miss, F3 slip or failed lift, F4 handover collision, F5 left hand failed to acquire, F6 right hand failed to release, F7 drop during carry, F8 placement, F9 joint limit, F10 timeout):

| Variant | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|
| naive | F1 150 | F1 143, F3 7 | F1 150 | F1 150 | F1 150 |
| opt / opt_tuck | F1 150 | F1 150 | F1 150 | F1 150 | F1 150 |
| chain | F1 33, F3 117 | F1 25, F2 1, F3 121, F4 2, F5 1 | F1 33, F3 117 | F3 150 | F1 20, F2 3, F3 126, F6 1 |
| chain_contact | F1 33, F3 117 | F1 25, F2 1, F3 123, F6 1 | F1 33, F3 117 | F3 149, F6 1 | F1 20, F2 3, F3 121, F5 5, F6 1 |

**Reference: what the Revo2 embodiment can do.** The privileged scripted expert (the same controller that taught the Dex3 policy, run on Revo2 with the Revo2 chain and one re-tuned grasp setting: palm 2 cm deeper, squeeze 0.5 rad) reaches **100 / 92.0 / 76.0 / 100 / 68.7%** on C1–C5 (`results/eval/expert_revo2.json`). Its failures are drops during the carry (F7) under physics shift and at the held-out pose. The task is feasible on Revo2. Stage B's failures come from the *transfer*, not from the hand's capability.

## Why it fails: one mechanism per variant

**1. `naive`: open is not mapped to open, so the policy never starts (F1).**
The Dex3 thumb joints `thumb_0` (−1.05…1.05) and `thumb_1` (−1.05…0.61) are open at mid-range. The Revo2 thumb joints (0…1.52, 0…1.05) are open at their lower limit. A range-normalised map sends the open Revo2 hand to a Dex3 thumb pinned at both joint limits (−1.05, −1.05), a state the policy never saw. The policy answers by closing the hand where it stands. The palm drifts *away* from the object (20.1 → 22.1 cm in the first 0.8 s) and the fingertips never come within 15 cm of it.

**2. `opt` / `opt_tuck`: the Dex3 pre-shape is not reproducible with Revo2 fingertips, so the hand closes during the reach and the policy hovers (F1).**
In the Dex3 aperture pre-shape the thumb points straight down, 11.8 cm below the palm, with the fingers curled to 8.5 cm depth. Fingertip least squares can only approach that thumb target by rotating the Revo2 metacarpal to about 1.47 rad and flexing all fingers to 0.8–0.9 rad. The Revo2 hand is therefore half-closed before the reach. Through the inverse map the policy sees a closing hand, and it holds position about 11 cm from the object. Fingertip error is the *lowest* of all variants (16 mm), so low fingertip-tracking error does not mean the task-relevant geometry (open aperture around the bar) was preserved. Whether the ring and pinky follow or stay tucked makes no difference. Cost: the optimisation takes about 25 ms per control step on one core, above the 20 ms budget at 50 Hz.

**3. `chain`: the approach transfers; the grasp-completion cue does not (F3).**
The synergy map keeps "open pre-shape ↔ open pre-shape" and "closing ↔ closing". The policy approaches, descends and closes as on Dex3: 98% of episodes touch the bar and 85% detect a hold. Then it stalls:
- **The policy waits for a hand state Revo2 never reaches.** On Dex3, the fingers closing on the bar reach measured chain progress 7.8–8.0 of 8. The policy learned to commit there: command the squeeze (0.38–0.49 rad past the chain end), then lift. On Revo2 the same chain stops on the bar at progress ≈ 6. The inverse map honestly reports ≈ 6, so the policy keeps commanding "a little further" (≈ 6.5) and never squeezes or lifts. Trace: `obj z` stays at the stand for 100+ steps with the hand at 0.8 rad, whereas the expert on Revo2 commands 1.1 rad and lifts. This is a closed-loop failure: the source policy's grasp completion is conditioned on proprioception, and the two hands' proprioception at "grasp complete" differs.
- **Hand–table contact in 43% of episodes.** The thumb, rotated under the palm, approaches deeper than the Dex3 thumb and sweeps the stand.
- **F1 on 17–22% of C1–C3 episodes.** The thumb is blocked by the stand lip before the fingertips reach the bar.

**4. `chain_contact`: giving the policy the cue is necessary but not sufficient.**
Showing a closed Dex3 hand whenever the Revo2 hand holds the object raises "reached lift" from 16% to 23%. The policy now proceeds, but it lifts before the Revo2 grip is built: its squeeze command is still mapped through the chain's last link, about 0.94 rad on the Revo2 fingers vs the expert's 1.1. In C4 (capsule) 99% of episodes end with the object dropped, mostly knocked off the stand while grasping (108/150) rather than at the lift (39/150). Pushing on the bar while closing also knocks it off the stand more often (hand–table contact 70%).

**History: the first Revo2 chain had no opposition.** The first chain search (Day 1) converged to a Revo2 thumb 9 cm *lateral* to the fingers at every aperture (a local optimum of a single-start search). With it, the expert reached 1% on Revo2 and `chain` lifted the bar in 15% of episodes, then collided at the handover. The search now adds a start with the thumb metacarpal fully rotated, which opposes the thumb under the palm (`scripts/find_grasp_postures.py`). The Revo2 expert went from 1% (first chain, Dex3 grasp settings, training distribution) to 84% (new chain, palm 2 cm deeper, squeeze 0.5 rad; 32-episode sweep) and 100% on C1. Results with the first chain are in commit 8342024 (`results/eval/stageB_chain.json` there).

## What this means for Stage C

Kinematic retargeting gets the policy to the object and through the closing motion. What it cannot transfer is **contact-conditioned behaviour**: when the grip is complete, how hard to squeeze, and how the grip holds during the lift. These depend on hand-specific contact geometry that a fixed correspondence does not capture. Stage C therefore learns a small residual on the Revo2 hand and palm commands on top of `chain_contact`, the variant that gets furthest, with the source policy frozen.
