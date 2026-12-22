# Stage B: Dex3 source policy on Revo2 through retargeting only (no fine-tuning)

Source: `checkpoints/dex3_source_v3.pt` (frozen; Stage A: C1 100%, C2 97.3%, C3 98.0%, C4 100%, C5 93.3%).
Retargeting layer: `policies/retarget.py`; correspondence: `configs/correspondence.yaml`.
Evaluation: the same matrix, seeds and metrics as Stage A (C1–C5 × 50 trials × 3 seeds = 750 episodes per variant).
Raw results: `results/eval/stageB_{naive,chain,opt,opt_tuck}.json`. Failure modes: `scripts/failure_analysis.py`, which writes `results/failures_stageB.{md,json}`.

## Variants

| Variant | Palm (grasp frame) | Hand joints (forward map) | Observation (inverse map) |
|---|---|---|---|
| `naive` | identity | per-joint linear map over normalised ranges, by joint name | inverse linear map |
| `opt` | virtual Dex3 palm 3 cm above the Revo2 palm (8.5 cm vs 5.5 cm grasp depth) | fingertip-position least squares (thumb ×2, index, middle) plus thumb→finger vectors; ring and pinky follow the middle finger | least squares of Dex3 fingertips onto the measured Revo2 fingertips |
| `opt_tuck` | same as `opt` | same, but ring and pinky stay open | same |
| `chain` | same as `opt` | grasp-synergy map: progress along the Dex3 aperture chain → the Revo2 chain posture at the same progress | inverse chain map |

## Result: 0% success for every variant

The funnel shows how far each variant gets. Rates are over all 750 episodes.

| Variant | episodes | success | right hand touched | right hand held | object rose > 3 cm | reached lift phase | hand–hand contact | hand–table contact | median closest tips–object (mm) | fingertip err (mm) | wrist err (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| naive | 750 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 152 | 32.5 | 3.0 |
| chain | 750 | 0.00 | 0.98 | 0.83 | 0.15 | 0.14 | 0.07 | 0.63 | 51 | 28.4 | 9.5 |
| opt | 750 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 111 | 15.3 | 6.0 |
| opt_tuck | 750 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 105 | 14.3 | 6.0 |

Failure modes per configuration (F1 approach/reach, F2 grasp miss, F3 slip or failed lift, F4 handover collision, F5 left hand failed to acquire, F6 right hand failed to release, F7 drop during carry, F8 placement, F9 joint limit, F10 timeout):

| Variant | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|
| naive | F1 150 | F1 143, F3 7 | F1 150 | F1 150 | F1 150 |
| chain | F3 116, F4 34 | F1 20, F3 130 | F1 11, F3 138, F4 1 | F3 150 | F1 96, F3 54 |
| opt | F1 150 | F1 150 | F1 150 | F1 150 | F1 150 |
| opt_tuck | F1 150 | F1 149, F3 1 | F1 150 | F1 150 | F1 150 |

Reference: the privileged scripted expert, grasp parameters re-tuned for Revo2 (32-episode sweep: palm 2 cm deeper, aperture centre 1 cm towards the thumb, squeeze 0.5 rad), reaches 22.7 / 16.7 / 21.3 / 12.0 / 38.0% on C1–C5 (`results/eval/expert_revo2.json`). It mostly fails with F3 (the bar slips during the lift). The same expert with its Dex3 parameters reaches 1%. So the embodiment can do the task, but not with the Dex3 grasp.

## Why it fails: one mechanism per variant

**1. `naive`: the open hand is not mapped to the open hand (observation mismatch → the policy never starts).**
The Dex3 thumb rotation (`thumb_0`, range −1.05…1.05) and `thumb_1` (−1.05…0.61) are open at mid-range. The Revo2 thumb joints (0…1.52, 0…1.05) are open at their lower limit. A range-normalised map sends the open Revo2 hand to a Dex3 thumb pinned at both joint limits (−1.05, −1.05), a state the policy never saw. The policy answers by closing the hand where it stands. The palm drifts *away* from the object (20.1 → 22.1 cm in the first 0.8 s) and the fingertips never come within 15 cm of it (median). Every failure is F1.

**2. `opt` / `opt_tuck`: the Dex3 pre-shape is not reproducible with Revo2 fingertips (the hand closes during the reach → the policy hovers).**
In the Dex3 aperture pre-shape the thumb points straight down, 11.8 cm below the palm, with the fingers curled to 8.5 cm depth. The Revo2 thumb's open direction is lateral (10.7 cm sideways), and it has only 2 actuated DoF. Least squares can only approach the downward thumb target by swinging the metacarpal to 1.47 rad (fully opposed) and flexing all fingers to 0.8–0.9 rad. The Revo2 hand is therefore half-closed before it reaches the bar. Through the inverse map the policy sees a closing hand during the reach, and it holds position about 20 cm from the object (wrist error 6 mm: it tracks its own commands, it just never approaches). Fingertip error is the *lowest* of all variants (14–15 mm). Low fingertip-tracking error does not mean the task-relevant geometry was preserved. Whether the ring and pinky follow or stay tucked makes no difference. Cost: the optimisation takes about 25 ms per control step on one core, above the 20 ms budget at 50 Hz.

**3. `chain`: the approach transfers; the grasp does not (F3), and lifted objects collide at the handover (F4).**
Mapping progress along each hand's own aperture chain keeps "open pre-shape ↔ open pre-shape" and "closed ↔ closed". The policy approaches, descends and closes as on Dex3: 98% of episodes touch the bar and 83% detect a hold. But only 15% raise it more than 3 cm:
- **No thumb opposition at the grasp.** In the Revo2 aperture chain (`configs/grasp_postures.json`) the thumb tip stays 9 cm *lateral* to the finger line at every aperture (Dex3: 0.2 cm). Revo2's 2-DoF thumb cannot reach under the bar opposite the index and middle fingertips at 5.5 cm depth. The "pinch" is the bar pressed against the side of the thumb, and it slips as soon as the palm rises (F3; on Dex3, Stage A drops the object during the lift in 7 of 750 episodes).
- **Coupled distal joints.** Each Revo2 finger has 1 actuated DoF (the distal joint follows by a fixed coupling). The aperture closes by curling the whole finger, so the contact point moves up the finger instead of staying at the tip.
- **Too shallow.** Even with the 3 cm grasp-frame offset, the kinematic correspondence puts the Revo2 palm too high. The Revo2 expert sweep finds its best grasp a further 2 cm deeper.
- **Hand–table contact in 63% of episodes.** The lateral Revo2 thumb (10.7 cm out when open) sweeps the stand and table at the grasp height designed for Dex3. At the held-out pose (C5) the thumb hits the stand before the fingertips reach the bar (F1 96/150).
- **Handover collision (F4, 34/150 on C1).** All C1 episodes that reach the lift phase fail at the handover with hand–hand contact. The Dex3 transfer pose leaves 14.5–14.7 cm between the palm centres (measured on the Dex3 expert at the start of the both-hold phase), enough for two 3-finger hands; the two 5-finger Revo2 hands, with their lateral thumbs, collide there.

## What this means for Stage C

The geometry that matters, opposition and depth, has to change: the frozen policy's grasp must be *deeper and differently shaped* on Revo2. That is exactly what a residual on the hand command and the palm motion can supply, while the source policy keeps the task structure (approach, phase timing, handover, place), which does transfer through `chain`. Stage C therefore fine-tunes on top of `chain`, the variant that reaches the grasp. The Revo2 scripted-expert reference (12–38%) shows that the grasp, not the arm or the task, limits Revo2.
