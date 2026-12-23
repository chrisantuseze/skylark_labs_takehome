# Stage C summary

Success rate (%) per config: 150 episodes (50 trials × 3 evaluation seeds) per trained policy, pooled over training seeds where several; brackets: 95% Wilson interval over the pooled episodes.

| Run | C1 | C2 | C3 | C4 | C5 | mean |
|---|---|---|---|---|---|---|
| Stage A (Dex3 source) | 100.0 [98–100] | 97.3 [93–99] | 98.0 [94–99] | 100.0 [98–100] | 93.3 [88–96] | 97.7 |
| Stage B before (chain_contact) | 0.0 [0–2] | 0.0 [0–2] | 0.0 [0–2] | 0.0 [0–2] | 0.0 [0–2] | 0.0 |
| Stage B (grasp frame, final) | 24.0 [18–31] | 26.7 [20–34] | 28.0 [21–36] | 73.3 [66–80] | 18.7 [13–26] | 34.1 |
| **Stage C final: PPO residual on grasp-frame base, 3 training seeds pooled** | 100.0 [99–100] | 95.8 [93–97] | 100.0 [99–100] | 100.0 [99–100] | 72.9 [69–77] | 93.7 |
| Stage C, released checkpoint: seed 0 | 100.0 [98–100] | 96.0 [92–98] | 100.0 [98–100] | 100.0 [98–100] | 89.3 [83–93] | 97.1 |
| Side experiment: 3-seed ensemble | 100.0 [98–100] | 99.3 [96–100] | 100.0 [98–100] | 100.0 [98–100] | 96.7 [92–99] | 99.2 |
| Side experiment: ensemble distilled into one network | 100.0 [98–100] | 98.7 [95–100] | 100.0 [98–100] | 100.0 [98–100] | 98.0 [94–99] | 99.3 |
| Comparison: teacher adapter +-0.25, grasp-frame base (3 seeds) | 82.2 [78–85] | 61.3 [57–66] | 56.0 [51–61] | 88.0 [85–91] | 15.6 [12–19] | 60.6 |
| Comparison: teacher residual unbounded, grasp-frame base (1 seed) | 100.0 [98–100] | 72.7 [65–79] | 65.3 [57–72] | 93.3 [88–96] | 6.7 [4–12] | 67.6 |
| Comparison: teacher residual DAgger, chain_contact base (3 seeds) | 100.0 [99–100] | 81.8 [78–85] | 76.7 [73–80] | 98.9 [97–100] | 38.9 [34–43] | 79.2 |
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
| teacher residual DAgger, revo2_residual_bc_s1 (labels from the Revo2 scripted teacher) | 1,114,381 | 3,200 | 43 min (CPU) | 0 |
| teacher residual DAgger, revo2_residual_bc_s2 (labels from the Revo2 scripted teacher) | 1,086,284 | 3,200 | 41 min (CPU) | 0 |
| PPO residual seed 0 (36 parallel envs) | 10,008,576 | 72,072 | 120 min (CPU) | 0 |
| PPO residual seed 1 (13 parallel envs) | 10,000,640 | 67,934 | 270 min (CPU) | 0 |
| PPO residual seed 2 (13 parallel envs) | 10,000,640 | 52,456 | 269 min (CPU) | 0 |
| side experiment: distillation of the 3 seeds into one network (40 workers) | 862,762 | 8,000 | 14 min (CPU) | 0 |
