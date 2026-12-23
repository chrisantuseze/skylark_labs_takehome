# Model card: `revo2_gf_ppo_s0` (released Stage C checkpoint)

The only trained module in Stage C: a residual policy that corrects the retargeted actions of the **frozen**
Dex3 source policy so that they work on BrainCo Revo2 Touch hands. It is used with
`checkpoints/dex3_source_v3.pt` and the grasp-frame retargeting layer, never on its own: with the source
action removed it scores 0% (`results/eval/ablation_stageC_s0_zero_source.json`).

Seed 0 is one of three identical training runs (seeds 0, 1, 2). It was named the exported checkpoint as the
first run, before any test result existed (`docs/FINDINGS.md` §12, DEVIATIONS L26). The method's result is
reported over all three seeds.

| Field | Value |
|---|---|
| Files | `ppo.zip` (SB3 PPO, final checkpoint at 10 M steps; sha256 `de0998bb…6a11e`), `vecnorm.pkl` (observation normalisation; `b1acd9fd…de43a8`), `meta.json`, `curve.json` (learning curve) |
| Embodiment | Unitree G1_29DoF (fixed base) + BrainCo Revo2 Touch hands (6 actuators per hand) |
| Control rate | 50 Hz policy, 500 Hz physics (MuJoCo) |
| Input (185-D) | Dex3-frame source observation (137-D, produced by the retargeting layer's inverse map), the source action (26-D), Revo2 hand joint positions (12) and fingertip touch (10); normalised with the stored running statistics |
| Output (24-D) | Correction in [-1, 1], scaled and added to the retargeted source action: palm pose ×0.3 and fingers ×0.5 of the full command range per side; the sum is clipped to [-1, 1] |
| Training | `scripts/train_residual.py --mode chain --contact-aware --grasp-frame --steps 10000000 --n-envs 36 --seed 0 --log-std -1.5` (`make train-C`). PPO, SB3 defaults otherwise; reward = task-phase progress − 5 per drop − 0.005·‖correction‖² |
| Training data | Simulation only, training distribution (`configs/eval_matrix.yaml` `train`): 4 objects, object xy ±5 cm, yaw ±30°, mass/friction/gain randomisation. No held-out object or pose. **0 real or teleoperation samples**, no demonstrations |
| Compute (M5) | 10.0 M simulated steps, 72,072 episodes, 2.0 h on CPU (36 parallel environments) |

## Exactly what is updated

| Module | Parameters | Status |
|---|---|---|
| Dex3 source policy `net.0`–`net.9`: 4 linear layers (137→512→512→512→26) + 3 LayerNorms, and its stored observation normalisation | 612,378 | **frozen**: identical bytes to Stage A |
| Retargeting layer (inverse and forward maps, grasp frame) | none learnable; one calibration file from Dex3 rollouts | **fixed** |
| Arm IK, arm PD gains, Revo2 hand PD gains | set when the models are built | **unchanged** |
| **Residual actor** `mlp_extractor.policy_net.0` (185→256), `policy_net.2` (256→256), `action_net` (256→24), SiLU | **119,576** | **trained**; output layer initialised to zero, so training starts exactly at Stage B |
| Exploration noise `log_std` (24) | 24 | trained, used only for sampling during training |
| Critic `mlp_extractor.value_net.*`, `value_net` | 113,665 | trained, used only during training; not used at deployment |

No adapter is inserted into the source network and no head is replaced.

## Results (`results/RESULTS.md`)

| | C1 | C2 | C3 | C4 held-out object | C5 held-out pose | mean |
|---|---|---|---|---|---|---|
| **seed 0 (this checkpoint)** | 100 | 96.0 | 100 | 100 | 89.3 | 97.1 |
| 3 seeds pooled (method result) | 100 | 95.8 | 100 | 100 | 72.9 (seeds 89 / 71 / 59) | 93.7 |

| | C6 ellipsoid | C7 thin rod | C8 tall plank | C9 near | C10 far | C11 outer | C12 inner | mean |
|---|---|---|---|---|---|---|---|---|
| seed 0 | 100 | 100 | 100 | 58.7 | 74.7 | 92.7 | 82.0 | 86.9 |
| 3 seeds pooled | 98.4 | 69.1 | 100 | 42.2 | 68.2 | 95.8 | 72.7 | 78.1 |

Other results for seed 0:
- Validation V1 / V2: 75 / 100%.
- Drops: 1.5%. Excess-force episodes (> 15 N): 0.7%. Hand–table contact: 2.1%. No joint-limit episodes.
- Correction share of the executed action: 0.40 (palm 0.87, fingers 0.27).
- Inference: 2.9 ms per step median (p99 3.2 ms) on one CPU thread.
- Stress tests (mean of C1, C2, C5): +20 ms latency 92%, +40 ms 72%, 1 cm perception bias 81%.

## Limitations
- **Seed sensitivity.** The held-out pose C5 ranges 59–89% across the three training seeds. Report the pooled numbers when judging the method.
- **Near poses.** Objects closer to the body than the training range: 59% (pooled 42%). The scripted Revo2 teacher is also 47% there.
- **Privileged object state.** A real deployment needs a perception estimate. See `report/SIM2REAL.md`.

## Use
```bash
make eval-C          # or QUICK=1
```
```python
from policies.residual import ResidualAgent
agent = ResidualAgent("revo2", "checkpoints/dex3_source_v3.pt", residual="checkpoints/revo2_gf_ppo_s0",
                      mode="chain", contact_aware=True, grasp_frame=True)
agent.reset(env); action = agent.act(obs)   # env: envs.handover.HandoverEnv("revo2")
```
