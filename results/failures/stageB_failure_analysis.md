# Stage B: Dex3 source policy on Revo2 through retargeting only (no fine-tuning)

> **Update (Dec 22): Stage B is no longer 0%.** The last variant below, `grasp_frame`, reaches **24.0 / 26.7 / 28.0 / 73.3 / 18.7%** on C1–C5 (mean 34%). It fixes two correspondence errors found by comparing the policy's inputs on Revo2 with its inputs on Dex3 (section 5): the Revo2 grip twists the bar 30–55° in the hand, and the held-hand posture shown to the policy lacked the Dex3 squeeze. Sections 1–4 explain why the earlier variants scored 0%. The full story is in `docs/FINDINGS.md` (entries 7–8); videos are in `results/videos/before_after/`.

Source: `checkpoints/dex3_source_v3.pt` (frozen; Stage A: C1 100%, C2 97.3%, C3 98.0%, C4 100%, C5 93.3%).
Retargeting layer: `policies/retarget.py`; correspondence: `configs/correspondence.yaml`.
Evaluation: the same matrix, seeds and metrics as Stage A (C1–C5 × 50 trials × 3 seeds = 750 episodes per variant).
Raw results: `results/eval/stageB_*.json`. Failure modes: `scripts/failure_analysis.py`, which writes `results/failures/failures_stageB.{md,json}`.

## Variants

| Variant | Palm (grasp frame) | Hand joints (forward map) | Hand state shown to the policy (inverse map) |
|---|---|---|---|
| `naive` | identity | per-joint linear map over normalised ranges, by joint name | inverse linear map |
| `opt` | virtual Dex3 palm 1 cm above the Revo2 palm (aperture-grasp depths 8.5 vs 7.5 cm) | fingertip-position least squares (thumb ×2, index, middle) plus thumb→finger vectors; ring and pinky follow the middle finger | least squares of Dex3 fingertips onto the measured Revo2 fingertips |
| `opt_tuck` | same | same, ring and pinky stay open | same |
| `chain` | same | grasp synergy: progress along the Dex3 aperture chain → the Revo2 chain posture at the same progress | inverse chain map |
| `chain_contact` | same | same | same, but while the Revo2 hand holds the object the policy is shown a closed Dex3 hand |
| **`grasp_frame`** | while holding: a virtual Dex3 palm placed where a Dex3 hand would hold this object (Dex3 holding pose from source rollouts), frozen at grasp time | same as `chain` | while holding: the measured Dex3 holding posture; the object pose stays true |

The aperture chains (`configs/grasp_postures.json`) are each hand's own pre-computed closing synergy, from an 8 cm to a 0.5 cm thumb–finger aperture, derived from kinematics only.

## Result: 0% for the first five variants; 34% mean with `grasp_frame`

Rates are over all 750 episodes.

| Variant | success | right hand touched | right hand held | object rose > 3 cm | reached lift phase | hand–table contact | hand–hand contact | median closest tips–object (mm) | fingertip err (mm) | wrist err (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| naive | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 152 | 32.5 | 3.0 |
| opt | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 111 | 16.5 | 4.1 |
| opt_tuck | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 106 | 15.7 | 4.0 |
| chain | 0.00 | 0.98 | 0.85 | 0.17 | 0.16 | 0.43 | 0.01 | 68 | 18.1 | 8.4 |
| chain_contact | 0.00 | 0.98 | 0.85 | 0.23 | 0.23 | 0.70 | 0.00 | 68 | 19.6 | 8.6 |
| **grasp_frame** | **0.34** | 0.98 | 0.85 | 0.80 | 0.80 | 0.41 | 0.03 | 68 | 20.5 | 9.7 |

Failure modes (F1 approach/reach, F2 grasp miss, F3 slip or failed lift, F4 handover collision, F5 left hand failed to acquire, F6 right hand failed to release, F7 drop during carry, F8 placement, F9 joint limit, F10 timeout):

| Variant | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|
| naive | F1 150 | F1 143, F3 7 | F1 150 | F1 150 | F1 150 |
| opt / opt_tuck | F1 150 | F1 150 | F1 150 | F1 150 | F1 150 |
| chain | F1 33, F3 117 | F1 25, F2 1, F3 121, F4 2, F5 1 | F1 33, F3 117 | F3 150 | F1 20, F2 3, F3 126, F6 1 |
| chain_contact | F1 33, F3 117 | F1 25, F2 1, F3 123, F6 1 | F1 33, F3 117 | F3 149, F6 1 | F1 20, F2 3, F3 121, F5 5, F6 1 |
| grasp_frame (success 36 / 40 / 42 / 110 / 28) | F1 33, F3 34, F8 47 | F1 25, F2 1, F3 38, F5 1, F6 16, F7 13, F8 16 | F1 33, F3 34, F4 9, F5 3, F6 10, F7 12, F8 7 | F3 1, F4 1, F6 2, F7 8, F8 28 | F1 20, F2 3, F3 85, F4 2, F6 2, F7 5, F8 5 |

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

**5. `grasp_frame`: the grip twists the object; fix the frame the policy steers.**
`chain_contact` lifts the bar but then puts it back on the stand while still holding it. Two inputs were far out of the source policy's experience during the lift (measured in standard deviations of the Dex3 data at the same moment of the task):
- **Object orientation, up to 58 SD.** The Revo2 opposed thumb twists the bar 30–55° inside the grip; Dex3 holds it nearly aligned. The policy steers the carry from the object pose, so it keeps correcting a tilt it never saw and eventually re-grasps.
- **Hand posture, up to 111 SD.** While holding, a Dex3 hand is clearly squeezed (thumb joint 0.50 rad); `chain_contact` showed a closed but unsqueezed hand (0.04 rad). Of all input groups, the hand state moved the policy's lift command most when replaced with Dex3 values: fingertip positions +0.09 and joint angles +0.04, of a 0.24 gap (Dex3 0.35 vs Revo2 0.11).

The fix: when a hand closes, freeze the transform from the real Revo2 palm to the palm of a Dex3 hand holding *this* object at the Dex3 holding pose. While holding, the policy sees and steers that virtual palm. The object pose stays true, so the other hand still aims at the real bar. The hand posture shown is the measured Dex3 holding posture. The Dex3 holding pose and posture come from source rollouts on the training distribution (`scripts/calibrate_dex3_hold.py` → `configs/dex3_hold_frame.json`); no Revo2 data is used.

Two simpler versions failed, and how they failed shows why the frame matters. Shifting the virtual palm by the measured holding offset broke the approach (grasps 77 → 25%). Reporting a "straightened" object made the right hand carry correctly, but the left hand then aimed at a bar that wasn't there, so no handover completed. The diagnostics used 20-trial subsets of C1 and C2; nothing numeric was tuned on them (a stronger grip setting tested there was rejected).

What still fails: the reach (F1 on 13–22% of C1–C3, where the thumb meets the stand lip first), slips during the lift (F3, dominant at C5), and placement (F8). The left hand's release and placement run through the same grasp frame, so placement errors mean the virtual-palm approximation is not exact.

**History: the first Revo2 chain had no opposition.** The first chain search (Day 1) converged to a Revo2 thumb 9 cm *lateral* to the fingers at every aperture (a local optimum of a single-start search). With it, the expert reached 1% on Revo2 and `chain` lifted the bar in 15% of episodes, then collided at the handover. The search now adds a start with the thumb metacarpal fully rotated, which opposes the thumb under the palm (`scripts/find_grasp_postures.py`). The Revo2 expert went from 1% (first chain, Dex3 grasp settings, training distribution) to 84% (new chain, palm 2 cm deeper, squeeze 0.5 rad; 32-episode sweep) and 100% on C1. Results with the first chain are in commit 8342024 (`results/eval/stageB_chain.json` there).

## What this means for Stage C

Retargeting can carry the whole task across once the correspondence covers the *grasp frame*, not just joints and fingertips: what the policy observes while holding has to match what it saw on Dex3. What remains is contact-dependent detail that a fixed correspondence cannot capture: reaching around the stand lip, how firmly the Revo2 fingers hold while carrying, and placement. Stage C therefore adds a small, bounded adapter on top of `grasp_frame`, with the source policy and the retargeting frozen. (An earlier Stage C built on `chain_contact` needed a residual large enough to override the source; see `docs/FINDINGS.md` entry 10.)
