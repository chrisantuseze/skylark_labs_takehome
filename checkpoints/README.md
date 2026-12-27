# Checkpoints

| Path | What it is |
|---|---|
| `dex3_source_dit.pt` (+ `.json`, `.md` model card) | Stage A: the Dex3 flow-matching DiT source policy (5.2 M parameters), frozen before any Revo2 run |
| `revo2_dit_dppo_tdit/` | **Released Stage C** (training seed 0): the DiT with blocks 2–3 and output layers fine-tuned by DPPO through the DiT translator, with its model card |
| `revo2_dit_dppo_tdit_s1/` | The same recipe, training seed 1 (reproducibility check) |
| `revo2_dit_dppo/` | Ablation: the same DPPO run through the translator built for the MLP source |
| `revo2_dit_dppo_naive/` | Ablation: the same DPPO run without translators (stays at 0%) |
| `dit_clone/` | Ablation: DiT clones of Stage B (logs only; results in `results/eval/ablation_dit_clone_*`) |
| `dex3_source_v3.pt` (+ model card), `revo2_gf_ppo_s0/`–`s2/` | Appendix: the MLP source and its frozen-source + PPO-residual design (set aside) |
| `source_ft/` | Appendix: PPO on the MLP source's own layers (last 2 layers; all layers, which collapsed; and without translators) |
| `headswap/` | Appendix: the MLP head-swap ablation (new Revo2 input and output layers, no translators) |
| `experiments/` | Appendix: earlier MLP source versions, the PPO-from-scratch baseline and the MLP-era side experiments (ensemble distillation, teacher-DAgger residual, rejected challengers) |

Each DiT folder holds `policy.pt` (weights, flow and sampling settings, and the translator used, in its metadata),
`history.json` (per-update training and validation curve) and `log.txt`. The translator settings are in
`configs/translator_dit.json`. See the report, §3, for exactly which parameters are trained.
