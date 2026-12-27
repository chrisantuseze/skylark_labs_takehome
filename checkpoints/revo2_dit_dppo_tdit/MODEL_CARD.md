# Model card: Stage C, fine-tuned DiT for Revo2 (released, training seed 0)

| | |
|---|---|
| File | `checkpoints/revo2_dit_dppo_tdit/policy.pt` (sha256 `dad895bf…7635`) |
| Starting point | `checkpoints/dex3_source_dit.pt` |
| Robot | Unitree G1_29DoF, fixed base, BrainCo Revo2 Touch hands |
| Interface | the Dex3 interface, through the fixed DiT translator `configs/translator_dit.json` (T_obs: Revo2 → Dex3 observation; T_act: Dex3 action → Revo2 command) |
| Updated | transformer blocks 2 and 3, the final adaLN modulation and the output layer: 2.5 M parameters |
| Unchanged | observation normalisation, observation encoder, time embedding, input layer, blocks 0 and 1: 2.7 M parameters, bit-identical to the source |
| Method | DPPO: noise σ = 0.05 on the last 3 of 5 flow steps; each executed 8-step chunk is one RL step; PPO with clip 0.1, lr 1e-5, 5 epochs, target KL 0.02, γ = 0.99 per control step, GAE λ 0.95; value network 137 → 256 → 256 → 1 used in training only (`scripts/finetune_dit_dppo.py`) |
| Reward | the Stage C reward in `report/REPORT.md` §5 |
| Budget | 10 M simulated control steps (34.7 k episodes), 16 parallel simulations, about 3.3 h on one GPU |
| Selection | best mean success on the validation set V1/V2 (48 episodes each, checked every 50 updates): update 1600, 82.3% |
| Data | simulation only; 0 real or teleoperated samples |
| Result | 91.1% task success over C1–C5, 71.0% over C6–C12 (`results/eval/dit_dppo_tdit_*.json`) |
| Reproducibility | the same recipe with training seed 1 (`checkpoints/revo2_dit_dppo_tdit_s1/`) reaches 79.1% over C1–C5: within 6 points on C1–C4, but 28.7% on the held-out pose C5 (this checkpoint: 80.7%), with the same validation score. C5 performance depends on the training run. |
| Licence | MIT (repository `LICENSE`) |
| Sampling at deployment | as trained: σ = 0.05 on the last 3 flow steps (stored in the checkpoint's metadata) |
