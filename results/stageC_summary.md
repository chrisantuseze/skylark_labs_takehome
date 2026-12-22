# Stage C summary

Success rate (%) per config: 150 episodes (50 trials × 3 evaluation seeds) per trained policy, pooled over training seeds where several; brackets: 95% Wilson interval over the pooled episodes.

| Run | C1 | C2 | C3 | C4 | C5 | mean |
|---|---|---|---|---|---|---|
| Stage A (Dex3 source) | 100.0 [98–100] | 97.3 [93–99] | 98.0 [94–99] | 100.0 [98–100] | 93.3 [88–96] | 97.7 |
| Stage B (chain_contact) | 0.0 [0–2] | 0.0 [0–2] | 0.0 [0–2] | 0.0 [0–2] | 0.0 [0–2] | 0.0 |
| Stage C: residual DAgger (3 seeds) | 100.0 [99–100] | 81.8 [78–85] | 76.7 [73–80] | 98.9 [97–100] | 38.9 [34–43] | 79.2 |
| Baseline: Revo2 BC from scratch (2 seeds) | 84.3 [80–88] | 85.3 [81–89] | 73.3 [68–78] | 96.7 [94–98] | 15.0 [11–19] | 70.9 |
| Ablation: residual ignores arm joint state (1 seed) | 77.3 [70–83] | 72.7 [65–79] | 55.3 [47–63] | 45.3 [38–53] | 51.3 [43–59] | 60.4 |
| Ablation: egocentric residual (2 seeds) | 100.0 [99–100] | 84.0 [79–88] | 71.0 [66–76] | 94.7 [92–97] | 43.0 [38–49] | 78.5 |
| Reference: Revo2 scripted expert | 100.0 [98–100] | 92.0 [87–95] | 76.0 [69–82] | 100.0 [98–100] | 68.7 [61–76] | 87.3 |
| Low data: residual, 150 ep/round | 46.0 [38–54] | 54.0 [46–62] | 64.7 [57–72] | 37.3 [30–45] | 2.7 [1–7] | 40.9 |
| Low data: scratch, 150 ep/round | 31.3 [24–39] | 6.7 [4–12] | 20.0 [14–27] | 4.7 [2–9] | 0.7 [0–4] | 12.7 |
| Low data: residual, 50 ep/round | 0.0 [0–2] | 12.0 [8–18] | 10.7 [7–17] | 26.7 [20–34] | 7.3 [4–13] | 11.3 |
| Low data: scratch, 50 ep/round | 0.0 [0–2] | 1.3 [0–5] | 0.0 [0–2] | 0.0 [0–2] | 0.0 [0–2] | 0.3 |

## Adaptation cost (M5)

| Run | simulated steps | simulated episodes | wall clock | real / teleop samples |
|---|---|---|---|---|
| checkpoints/revo2_residual_bc_s1/meta.json | 1,114,381 | 3,200 | 43 min (CPU, 18 workers) | 0 |
| checkpoints/revo2_residual_bc_s2/meta.json | 1,086,284 | 3,200 | 41 min (CPU, 18 workers) | 0 |
