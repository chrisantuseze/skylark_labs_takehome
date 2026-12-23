# Checkpoints

| Path | What it is |
|---|---|
| `dex3_source_v3.pt` (+ `.json`, `.md` model card) | The frozen Dex3 source policy used by every stage |
| `revo2_gf_ppo_s0/` | **Released Stage C residual** (one PPO run), with its model card |
| `revo2_gf_ppo_s1/`, `revo2_gf_ppo_s2/` | The same recipe with seeds 1 and 2; together with seed 0 they give the pooled Stage C result |
| `experiments/` | Everything reported but not released: earlier source versions (`dex3_source_v1`, `v2`), the PPO-from-scratch baseline, the 6× correction-cost ablation (`rc03`), the rejected force-cost challenger (`v2_s*`), the teacher-DAgger residual, and the ensemble-distillation side experiment |

Each Stage C folder holds `ppo.zip` (SB3 policy), `vecnorm.pkl` (observation normalisation) and `meta.json`
(training command and cost). See the report, §3, for exactly which parameters are trained.
