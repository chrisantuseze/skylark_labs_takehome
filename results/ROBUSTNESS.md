# Robustness: generalisation sweep and sim-to-real stress tests

Diagnostics only: no model was selected on these runs (selection uses `configs/validation.yaml`, DEVIATIONS L21).

## Generalisation sweep (`configs/sweep.yaml`, 24 episodes per point)

| setting | A: Dex3 source | B: Revo2 retarget only | C: + PPO residual (single distilled model) | Revo2 scripted teacher |
|---|---|---|---|---|
| yaw_-50 | 0 | 0 | 88 | 17 |
| yaw_-40 | 92 | 0 | 50 | 79 |
| yaw_-30 | 100 | 0 | 100 | 100 |
| yaw_-20 | 100 | 33 | 100 | 100 |
| yaw_-10 | 100 | 33 | 100 | 100 |
| yaw_+0 | 100 | 25 | 100 | 100 |
| yaw_+10 | 100 | 38 | 100 | 100 |
| yaw_+20 | 100 | 38 | 100 | 100 |
| yaw_+30 | 100 | 0 | 100 | 100 |
| yaw_+40 | 79 | 0 | 100 | 96 |
| yaw_+50 | 4 | 0 | 71 | 58 |
| x_0.24 | 79 | 12 | 33 | 67 |
| x_0.27 | 100 | 33 | 100 | 83 |
| x_0.30 | 100 | 8 | 100 | 92 |
| x_0.33 | 100 | 46 | 100 | 100 |
| x_0.36 | 100 | 58 | 100 | 100 |
| x_0.39 | 100 | 54 | 96 | 75 |
| x_0.42 | 17 | 4 | 79 | 42 |

## Stress tests (C1, C2, C5; 20 trials × 3 seeds each; mean success %)

| Stage | none (test matrix) | +20 ms action latency | +40 ms action latency | object position noise 5 mm | object position bias 1 cm |
|---|---|---|---|---|---|
| A: Dex3 source | 97 | 92 | 9 | 96 | 74 |
| B: retarget only | 23 | 21 | 3 | 24 | 16 |
| C: + PPO residual (single distilled model) | 99 | 98 | 78 | 98 | 95 |
