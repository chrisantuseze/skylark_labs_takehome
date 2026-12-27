# One target per pipeline stage. Run inside the `skylark` conda env.
#   make setup && conda activate skylark
#   make assets test                    # build the G1+Dex3 / G1+Revo2 models, run the tests
#   make eval-A eval-B eval-C           # reproduce the main table from the released checkpoints
#   make eval-A eval-B eval-C QUICK=1   # 5 trials x 3 seeds per configuration (minutes, not hours)
#   make results                        # regenerate results/RESULTS.md, ROBUSTNESS.md and the plots
# Training the DiT source and Stage C uses one GPU (simulations run on CPU workers); evaluation is CPU-only.
# The MLP-source targets (appendix) are prefixed mlp-.
export MUJOCO_GL ?= egl
export OMP_NUM_THREADS ?= 1
PY ?= python
PROCS ?= 32
QUICK ?=
TRIALS := $(if $(QUICK),--trials 5,)
OUT := $(if $(QUICK),results/eval_quick,results/eval)
export DIT_FLOW_STEPS ?= 5
SRC := checkpoints/dex3_source_dit.pt
TR := configs/translator_dit.json
TKW := $(shell tr -d '\n' < configs/translator_dit.json)
C_FINAL := checkpoints/revo2_dit_dppo_tdit
C_SEED1 := checkpoints/revo2_dit_dppo_tdit_s1
DPPO := $(PY) scripts/finetune_dit_dppo.py --source $(SRC) --flow-steps 5 --n-envs 16 --val-procs 16 --val-every 50 --translator $(TR)
# MLP source (appendix)
MLP_SRC := checkpoints/dex3_source_v3.pt
RKW := "mode": "chain", "contact_aware": true, "grasp_frame": true
MLP_C := checkpoints/revo2_gf_ppo_s0
C_SEEDS := checkpoints/revo2_gf_ppo_s0 checkpoints/revo2_gf_ppo_s1 checkpoints/revo2_gf_ppo_s2
EVAL := $(PY) scripts/eval_policy.py --procs $(PROCS) $(TRIALS)

.PHONY: assignment2 setup third_party assets test spec render train-A train-C train-C-seed1 eval-C-seed1 \
        eval-A eval-B eval-C eval-ext validate results latency videos report \
        mlp-train-A mlp-train-C mlp-train-C-residual mlp-eval-A mlp-eval-B mlp-eval-C mlp-eval-C-residual mlp-results

setup:        ## create conda env, then pin every Python package to the exact versions used (requirements.lock.txt)
	conda env create -f environment.yml || conda env update -f environment.yml
	conda run -n skylark pip install -r requirements.lock.txt
third_party:  ## clone pinned upstream repos
	bash scripts/fetch_third_party.sh
assets: third_party  ## build G1+Dex3 and G1+Revo2 MJCF
	$(PY) scripts/build_assets.py
test: assets
	$(PY) -m pytest -q tests
spec: assets  ## requirement 1.1 spec table -> results/analysis/hand_spec.md
	$(PY) scripts/dump_hand_spec.py
render: assets
	$(PY) scripts/render_hands.py

## ---- training (optional: every checkpoint is released in checkpoints/; retraining writes *_retrained, never over them) ----
train-A:      ## Stage A: Dex3 DiT source policy (BC + takeover DAgger from the scripted expert, about 2 h on one GPU)
	$(PY) scripts/train_source_dit.py --out checkpoints/dex3_source_dit_retrained.pt
train-C:      ## Stage C: DPPO on the DiT's last 2 blocks + output layers through the DiT translator (seed 0, about 3.3 h on one GPU)
	$(DPPO) --seed 0 --out $(C_FINAL)_retrained
train-C-seed1: ## the same recipe, second training seed (reproducibility check)
	$(DPPO) --seed 1 --out $(C_SEED1)_retrained

## ---- evaluation: C1-C5 test matrix (configs/eval_matrix.yaml) ----
eval-A:       ## Stage A: Dex3 DiT source on Dex3 hands
	$(EVAL) --agent source --hand dex3 --ckpt $(SRC) --label dit_stageA --out $(OUT)/dit_stageA_eval_matrix.json
eval-B:       ## Stage B: DiT source + DiT translator on Revo2, no training
	$(EVAL) --agent retarget --hand revo2 --ckpt $(SRC) --label dit_stageB_tdit --agent-kw '$(TKW)' --out $(OUT)/dit_stageB_tdit_eval_matrix.json
eval-C:       ## Stage C: the released fine-tuned DiT (seed 0) + DiT translator
	$(EVAL) --agent retarget --hand revo2 --ckpt $(C_FINAL)/policy.pt --label dit_dppo_tdit --agent-kw '$(TKW)' --out $(OUT)/dit_dppo_tdit_eval_matrix.json
eval-C-seed1: ## Stage C, second training seed
	$(EVAL) --agent retarget --hand revo2 --ckpt $(C_SEED1)/policy.pt --label dit_dppo_tdit_s1 --agent-kw '$(TKW)' --out $(OUT)/dit_dppo_tdit_s1_eval_matrix.json
eval-ext:     ## A, B, C on the extended held-out set C6-C12 (configs/heldout_extended.yaml)
	$(EVAL) --matrix configs/heldout_extended.yaml --agent source --hand dex3 --ckpt $(SRC) --label dit_stageA_ext --out $(OUT)/dit_stageA_heldout_extended.json
	$(EVAL) --matrix configs/heldout_extended.yaml --agent retarget --hand revo2 --ckpt $(SRC) --label dit_stageB_ext --agent-kw '$(TKW)' --out $(OUT)/dit_stageB_tdit_heldout_extended.json
	$(EVAL) --matrix configs/heldout_extended.yaml --agent retarget --hand revo2 --ckpt $(C_FINAL)/policy.pt --label dit_stageC_ext --agent-kw '$(TKW)' --out $(OUT)/dit_dppo_tdit_heldout_extended.json
validate:     ## model selection set (configs/validation.yaml), never the test matrix
	$(EVAL) --matrix configs/validation.yaml --agent retarget --hand revo2 --ckpt $(C_FINAL)/policy.pt --label val_dit_stageC --agent-kw '$(TKW)' --out $(if $(QUICK),results/eval_quick,results/validation)/dit_dppo_tdit.json

## ---- appendix: MLP source ----
mlp-train-A:  ## MLP source policy (BC + DAgger from the scripted expert)
	$(PY) scripts/train_source.py --mix takeover --mask arm_q,arm_qd --device cpu --out checkpoints/dex3_source_retrained.pt
mlp-train-C:  ## MLP Stage C, PPO on the source's last 2 layers through the MLP translator
	$(PY) scripts/train_source_ft.py --train-layers 6,9 --lr 1e-5 --n-envs 16 --out checkpoints/source_ft/last2_lr1e-5_retrained
mlp-train-C-residual: ## shelved MLP design: frozen source + PPO residual (seed 0)
	$(PY) scripts/train_residual.py --mode chain --contact-aware --grasp-frame --steps 10000000 --n-envs 36 --seed 0 --log-std -1.5 --out $(MLP_C)_retrained
mlp-eval-A:
	$(EVAL) --agent source --hand dex3 --ckpt $(MLP_SRC) --label stageA --out $(OUT)/stageA.json
mlp-eval-B:
	$(EVAL) --agent retarget --hand revo2 --ckpt $(MLP_SRC) --label stageB_grasp_frame --agent-kw '{$(RKW)}' --out $(OUT)/stageB_grasp_frame.json
mlp-eval-C:
	$(EVAL) --agent retarget --hand revo2 --ckpt checkpoints/source_ft/last2_lr1e-5/source_ft.pt --label mlp_srcft --agent-kw '{$(RKW)}' --out $(OUT)/mlp_srcft_eval_matrix.json
mlp-eval-C-residual:
	$(EVAL) --agent residual --hand revo2 --ckpt $(MLP_SRC) --label stageC_ppo_s0 --agent-kw '{"residual": "$(MLP_C)", $(RKW)}' --out $(OUT)/stageC_ppo_s0.json
mlp-results:
	$(PY) scripts/make_results_mlp.py

## ---- reporting ----
results:      ## tables and plots from the saved evaluation files
	$(PY) scripts/make_results.py
	$(PY) scripts/stress_table_dit.py
	$(PY) scripts/plot_stageC_dppo.py
	$(PY) scripts/preservation_dit.py
latency:      ## M4: per-step inference time (DiT: median step and one network call)
	$(PY) scripts/measure_latency_dit.py
videos:       ## labeled A/B/C side-by-side videos, CPU rendering (keep LP_NUM_THREADS low on shared machines)
	LP_NUM_THREADS=1 $(PY) scripts/render_videos.py --set stages --n 3 --procs 16 \
	  --configs C1_nominal,C2_pose_shift,C3_physics_shift,C4_heldout_object,C5_heldout_pose,C6_heldout_ellipsoid,C7_heldout_thin_rod,C8_heldout_tall_plank,C9_heldout_pose_near,C10_heldout_pose_far,C11_heldout_pose_outer,C12_heldout_pose_inner
report:       ## architecture diagram + report/REPORT.pdf (pandoc + pdflatex)
	$(PY) scripts/make_architecture.py
	cd report && pandoc REPORT.md -f markdown -o REPORT.pdf --pdf-engine=pdflatex -H pdf_header.tex -V geometry:margin=1.6cm -V fontsize=10pt -V colorlinks=true --resource-path=.

assignment2:  ## Assignment 2 diagram + docs/ASSIGNMENT2.pdf (pipeline document, no code)
	$(PY) scripts/make_a2_architecture.py
	cd docs && pandoc ASSIGNMENT2.md -f markdown -o ASSIGNMENT2.pdf --pdf-engine=pdflatex -H ../report/pdf_header.tex -H pdf_header_a2.tex -V geometry:margin=1.3cm -V fontsize=10pt -V colorlinks=true --resource-path=.
