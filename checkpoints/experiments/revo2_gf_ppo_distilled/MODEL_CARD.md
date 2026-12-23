# Model card: `revo2_gf_ppo_distilled` (side experiment, not the released Stage C)

> **Not the deployed system.** The released Stage C checkpoint is the single PPO run `checkpoints/revo2_gf_ppo_s0` ([model card](../../revo2_gf_ppo_s0/MODEL_CARD.md)); the method is reported over 3 seeds. This checkpoint is kept as a variance-reduction experiment: the 3 seeds' averaged correction distilled into one network (DEVIATIONS L25–L26).

A single residual policy that corrects the retargeted actions of the
**frozen** Dex3 source policy so that they work on BrainCo Revo2 Touch hands. It is used together with
`checkpoints/dex3_source_v3.pt` and the grasp-frame retargeting layer, never on its own: with the source
action removed it scores 0% (`results/eval/ablation_stageC_s0_zero_source.json`).

| Field | Value |
|---|---|
| Files | `ppo.zip` (SB3 PPO; sha256 `3303f3e3…f9cfd4`), `vecnorm.pkl` (observation normalisation; `b1acd9fd…de43a8`), `meta.json` |
| Embodiment | Unitree G1_29DoF (fixed base) + BrainCo Revo2 Touch hands (6 actuators per hand) |
| Control rate | 50 Hz policy, 500 Hz physics (MuJoCo) |
| Input (185-D) | Dex3-frame source observation (137-D, produced by the retargeting layer's inverse map), the source action (26-D), Revo2 hand joint positions and touch (22-D); normalised with the stored running statistics |
| Output (24-D) | Correction in [-1, 1], scaled per channel and added to the retargeted source action: palm pose ×0.3 and fingers ×0.5 of the full command range per side |
| Network | MLP 2 × 256, SiLU; separate 2 × 256 value network (not used at inference); 233 k parameters in total |
| How it was trained | (1) Three PPO residuals (`revo2_gf_ppo_s{0,1,2}`), 10 M simulated steps each, reward = task phases + drop penalty − 0.005·‖correction‖². (2) Their averaged correction is distilled into this single network (`scripts/distill_residual.py`): 8 DAgger-style rounds × 1,000 episodes, about 860 k labelled steps, initialised from seed 0 |
| Training data | Simulation only, on the training distribution (`configs/eval_matrix.yaml` `train`: 4 objects, object xy ±5 cm, yaw ±30°, mass/friction/gain randomisation). No held-out object or pose. **0 real or teleoperation samples**; no demonstrations |
| Compute (M5) | CPU only. PPO: 2.0 h (seed 0, 36 envs) and 4.5 h (seeds 1, 2, 13 envs). Distillation: 14 min on 40 workers |
| Selection | Rule fixed before the run (DEVIATIONS L25): final distillation round, deployed if validation success is within 2 points of the ensemble's. Validation V1 / V2: 100 / 100% |
| Frozen alongside it | The Dex3 source network, the retargeting layer (including the grasp frame calibrated from Dex3 rollouts), IK, PD controllers |

## Results (150 episodes per configuration; `results/RESULTS.md`)

| C1 nominal | C2 pose shift | C3 physics shift | C4 held-out object | C5 held-out pose | mean |
|---|---|---|---|---|---|
| 100 | 98.7 | 100 | 100 | 98.0 | **99.3** |

| C6 ellipsoid | C7 thin rod | C8 tall plank | C9 near pose | C10 far pose | C11 outer pose | C12 inner pose | mean |
|---|---|---|---|---|---|---|---|
| 100 | 38.7 | 100 | 47.3 | 93.3 | 100 | 88.7 | **81.1** |

- Inference: 2.5 ms per step median, 2.6 ms p99, single CPU thread.
- Excess-force episodes: 0.5%; drops: 0.1%.
- Correction share of the executed action: 0.40 (palm 0.88, fingers 0.27).

## Limitations
- Thin objects (rod radius 1.0 cm) are dropped during the two-hand hold. Seed 0 alone handles them, but the averaged correction does not (`docs/FINDINGS.md` §15).
- Object poses closer to the body than the training range fail at reach and grasp (47%).
- The policy uses privileged object state from the simulator. A real deployment needs a perception estimate; a 1 cm constant bias costs 4 points (`results/ROBUSTNESS.md`).
- Success falls to 78% with 40 ms of added action latency; this sensitivity is inherited from the source.
- Simulation only. See `report/SIM2REAL.md`.

## Use
```bash
make eval-C          # or QUICK=1
```
```python
from policies.residual import ResidualAgent
agent = ResidualAgent("revo2", "checkpoints/dex3_source_v3.pt", residual="checkpoints/experiments/revo2_gf_ppo_distilled",
                      mode="chain", contact_aware=True, grasp_frame=True)
agent.reset(env); action = agent.act(obs)   # env: envs.handover.HandoverEnv("revo2")
```
