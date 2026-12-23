# G1_29DoF: Dex3-1 → BrainCo Revo2 Touch hand transfer for bimanual handover

**Assigned task:** Skylark Labs Robotics take-home, **Assignment 1**: manipulation embodiment transfer
(bimanual object handover) from Unitree Dex3-1 hands to BrainCo Revo2 Touch hands on a fixed-base
Unitree G1_29DoF, in MuJoCo.

**Read first:** [`report/REPORT.md`](report/REPORT.md) (also as [PDF](report/REPORT.pdf), 5 pages) ·
[architecture](report/architecture.png) · [sim-to-real plan](report/SIM2REAL.md) ·
[all results](results/RESULTS.md) · [anticipated reviewer questions](docs/REVIEWER_QA.md)

![Architecture](report/architecture.png)

## Results

Task success (%), 150 episodes per cell, 95% Wilson intervals in [`results/RESULTS.md`](results/RESULTS.md):

| Stage | C1 nominal | C2 pose shift | C3 physics shift | C4 held-out object | C5 held-out pose | mean | C6–C12 extra held-out (mean of 7) |
|---|---|---|---|---|---|---|---|
| **A**: Dex3 source policy on Dex3 | 100 | 97.3 | 98.0 | 100 | 93.3 | 97.7 | 85.6 |
| **B**: frozen source on Revo2, retargeting only | 24.0 | 26.7 | 28.0 | 73.3 | 18.7 | 34.1 | 17.8 |
| **C**: B + one trained residual network | **100** | **98.7** | **100** | **100** | **98.0** | **99.3** | **81.1** |
| PPO from scratch, same budget, no source | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- **Stage B** is the frozen source driving Revo2 through fixed retargeting maps. Five earlier maps scored 0%; why each one failed, and why the grasp-frame map works, is explained in [`results/stageB_failure_analysis.md`](results/stageB_failure_analysis.md) and report §4.
- **Stage C** adds a single bounded residual MLP. The Dex3 policy, the retargeting and the controllers stay frozen. Training was CPU-only, with 0 real or teleoperated samples.
- **Limitations** are reported, not hidden. On the extra held-out set Stage C is weaker than the source on a thin rod (39 vs 93%) and an object placed close to the body (47 vs 77%) ([`docs/FINDINGS.md`](docs/FINDINGS.md) §15).

**Videos:**
- [`results/videos/stages/`](results/videos/stages/): A | B | C side by side, 3 episodes for every configuration C1–C12. Episodes are the first evaluation seeds, not picked by outcome.
- [`results/videos/before_after/`](results/videos/before_after/): Stage B before and after the grasp-frame fix.

## Reproduce

```bash
make setup && conda activate skylark      # conda env + exact package versions (requirements.lock.txt)
make assets test                          # fetch pinned upstream repos, build the G1+Dex3 / G1+Revo2 MJCF, 24 tests
make eval-A eval-B eval-C                 # main table from the released checkpoints (add QUICK=1 for a quick check: about 10 s per stage on 30 cores)
make eval-ext validate results            # extended held-out set, validation set, tables and plots
make train-A / train-C / distill-C        # optional: retrain (CPU)
make videos report                        # videos, architecture diagram, report PDF
```

A fresh clone reproduces the committed evaluation episodes (report §8).

## Checkpoints

| File | What | Card |
|---|---|---|
| `checkpoints/dex3_source_v3.pt` | Stage A source policy, **frozen** | [`dex3_source_v3.md`](checkpoints/dex3_source_v3.md) |
| `checkpoints/revo2_gf_ppo_distilled/` | Stage C residual: the deployed single network | [`MODEL_CARD.md`](checkpoints/revo2_gf_ppo_distilled/MODEL_CARD.md) |
| `checkpoints/revo2_gf_ppo_s{0,1,2}/` | the three PPO seeds it was distilled from | `meta.json` |
| `configs/dex3_hold_frame.json` | grasp-frame calibration from Dex3 source rollouts | `scripts/calibrate_dex3_hold.py` |

## Repository map

| Path | Contents |
|---|---|
| `envs/handover.py` | MuJoCo handover environment, metrics, randomisation |
| `policies/` | scripted expert, source MLP, retargeting (`retarget.py`), residual agent (`residual.py`) |
| `scripts/` | asset build, training (`train_source.py`, `train_residual.py`, `distill_residual.py`), evaluation (`eval_policy.py`), analysis and plots |
| `configs/` | test matrix, extended held-out set, validation set, correspondence, grasp postures |
| `results/` | evaluation JSONs, tables, plots, videos |
| `docs/FINDINGS.md` | discoveries and fixes, with evidence |
| `DEVIATIONS.md` | every deviation from the brief and every decision rule (D1–D4, L1–L25) |
| `THIRD_PARTY.md` | upstream repos (pinned commits), Python packages, licences |
| `PLAN.md` | execution plan and progress log |
