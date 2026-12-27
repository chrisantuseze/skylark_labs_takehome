# Robustness: sim-to-real stress tests (DiT design)

Diagnostics only: no model was selected on these runs (selection uses `configs/validation.yaml`). C1, C2 and C5; the stressed runs use 20 trials × 3 seeds, the unstressed column is the test-matrix run (50 × 3). Latency delays every action by whole 20 ms control steps; noise is per-step Gaussian on the observed object position; bias is a fixed per-episode offset of that size. MLP-source results: `results/appendix_mlp/ROBUSTNESS.md`.

| Stage (mean success %) | none | +20 ms action latency | +40 ms action latency | object position noise 5 mm | object position bias 1 cm |
|---|---|---|---|---|---|
| A: Dex3 DiT source on Dex3 | 92 | 55 | 44 | 87 | 79 |
| B: DiT translator only | 12 | 5 | 6 | 11 | 12 |
| C: DPPO fine-tuned (seed 0, released) | 88 | 85 | 62 | 89 | 85 |
