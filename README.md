# G1_29DoF: Dex3-1 → BrainCo Revo2 Touch hand transfer for bimanual handover

**Assigned task:** Skylark Labs Robotics take-home, **Assignment 1**: manipulation embodiment transfer
(bimanual object handover) from Unitree Dex3-1 hands to BrainCo Revo2 Touch hands on a fixed-base
Unitree G1_29DoF, in MuJoCo.

**Read first:** [`report/REPORT.md`](report/REPORT.md) (also as [PDF](report/REPORT.pdf), 9 pages with the appendix) ·
[architecture](report/architecture.png) · [sim-to-real plan](report/SIM2REAL.md) ·
[all results](results/RESULTS.md)

**Assignment 2 (bonus):** a technical pipeline, no code, for bimanual bottle insertion on the G1 with Revo2
Touch hands using GR00T N1.7 and GEAR-SONIC: [`docs/ASSIGNMENT2.md`](docs/ASSIGNMENT2.md)
([PDF](docs/ASSIGNMENT2.pdf); `make assignment2`).

![Architecture](report/architecture.png)

## Results

Task success (%), 150 episodes per cell, 95% Wilson intervals in [`results/RESULTS.md`](results/RESULTS.md):

| Stage | C1 nominal | C2 pose shift | C3 physics shift | C4 held-out object | C5 held-out pose | mean | C6–C12 extra held-out (mean of 7) |
|---|---|---|---|---|---|---|---|
| **A**: Dex3 DiT source policy on Dex3 | 98.7 | 94.0 | 90.0 | 96.7 | 84.0 | 92.7 | 80.1 |
| **B**: same policy on Revo2, DiT translator only | 3.3 | 20.7 | 0.7 | 0.0 | 12.0 | 7.3 | 6.4 |
| **C**: B + last layers fine-tuned with DPPO (released, seed 0) | **92.7** | **91.3** | **92.0** | **98.7** | **80.7** | **91.1** | **71.0** |
| C, same recipe, second training seed | 89.3 | 85.3 | 92.0 | 100.0 | 28.7 | 79.1 | 64.8 |
| B or C without the translators | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- **Source policy:** a flow-matching diffusion transformer (5.2 M parameters) that predicts 16-step action chunks and executes 8 ([model card](checkpoints/dex3_source_dit.md)).
- **Stage B** drives Revo2 through two fixed translators (Revo2 observation → Dex3 observation, Dex3 action → Revo2 command), calibrated for this source ([`configs/translator_dit.json`](configs/translator_dit.json); report §4).
- **Stage C** fine-tunes the policy's own transformer blocks 2–3 and output layers (2.5 M of 5.2 M parameters) with DPPO in simulation (`make train-C`, about 3.3 h on one GPU). The encoder and blocks 0–1 stay bit-identical; [report §3](report/REPORT.md) lists exactly what is updated. The fine-tuned policy's commands differ from the source's by 9%. There were 0 real or teleoperated samples.
- **Limitations** are reported, not hidden: a second training seed reaches only 28.7% at the held-out pose C5 (released seed: 80.7%), the thin rod (40%), a stronger grip than the source (over 15 N in 47% of episodes), and a network call of 14 ms on a GPU but about 50 ms on one CPU core, so deployment computes chunks asynchronously (report §7–8).
- **Appendix:** ablations (no translators, the MLP-built translator, other fine-tuning methods) and the earlier MLP-source designs, including the frozen-MLP + residual design that was set aside ([report appendix](report/REPORT.md), [`results/appendix_mlp/`](results/appendix_mlp/)).

**Videos:**
- [`results/videos/stages/`](results/videos/stages/): A | B | C (seed 0) side by side, 3 episodes for every configuration C1–C12. Episodes are the first evaluation seeds, not picked by outcome.
- [`results/videos/appendix_mlp/`](results/videos/appendix_mlp/): the MLP-source designs (residual, its 3-seed ensemble and distilled side experiment, and Stage B before and after the grasp frame).

## Reproduce

```bash
make setup && conda activate skylark      # conda env + exact package versions (requirements.lock.txt)
make assets test                          # fetch pinned upstream repos, build the G1+Dex3 / G1+Revo2 MJCF, 24 tests
make eval-A eval-B eval-C eval-C-seed1    # main table from the released checkpoints (add QUICK=1 for a quick check, written to results/eval_quick/)
make eval-ext validate results            # extended held-out set, validation set, tables and plots
make train-A / train-C                    # optional: retrain the DiT source (about 2 h) / Stage C (about 3.3 h), one GPU; writes *_retrained
make videos report                        # videos, architecture diagram, report PDF
```

A fresh clone reproduces the committed evaluation episodes (report §9).

## Checkpoints

| File | What | Card |
|---|---|---|
| `checkpoints/dex3_source_dit.pt` | Stage A DiT source policy, **frozen** | [`dex3_source_dit.md`](checkpoints/dex3_source_dit.md) |
| `checkpoints/revo2_dit_dppo_tdit/` | Stage C fine-tuned DiT, **released** (seed 0) | [`MODEL_CARD.md`](checkpoints/revo2_dit_dppo_tdit/MODEL_CARD.md) |
| `checkpoints/revo2_dit_dppo_tdit_s1/` | the same recipe, seed 1 (reproducibility check) | — |
| `configs/translator_dit.json`, `configs/dex3_hold_frame_dit.json` | the DiT translator and its grasp-frame calibration | `scripts/calibrate_dex3_hold.py` |
| `checkpoints/dex3_source_v3.pt`, `checkpoints/revo2_gf_ppo_s*/`, `checkpoints/source_ft/` | appendix: MLP source, its residual design and its last-layer fine-tuning | [`dex3_source_v3.md`](checkpoints/dex3_source_v3.md) |

## Repository map

| Path | Contents |
|---|---|
| `envs/handover.py` | MuJoCo handover environment, metrics, randomisation |
| `policies/` | scripted expert, DiT policy (`chunk_dit.py`), translators (`retarget.py`); appendix: source MLP, residual agent |
| `scripts/` | asset build, training (`train_source_dit.py`, `finetune_dit_dppo.py`; appendix: `train_source.py`, `train_source_ft.py`, `train_residual.py`), evaluation (`eval_policy.py`), analysis and plots |
| `configs/` | test matrix, extended held-out set, validation set, correspondence, grasp postures |
| `results/` | evaluation JSONs, tables, plots, videos |
| `docs/ASSIGNMENT2.md` | Assignment 2 pipeline document and its diagram (`scripts/make_a2_architecture.py`) |
| `DEVIATIONS.md` | every deviation from the assignment and every decision rule (D1–D4, L1–L26) |
| `THIRD_PARTY.md` | upstream repos (pinned commits), Python packages, licences |
| `LICENSE` | MIT, for this repository's code and checkpoints |
