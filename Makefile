# One target per pipeline stage. Run inside the `skylark` conda env.
#   make setup && conda activate skylark
#   make assets test                    # build the G1+Dex3 / G1+Revo2 models, run the tests
#   make eval-A eval-B eval-C           # reproduce the main table from the released checkpoints
#   make eval-A eval-B eval-C QUICK=1   # 5 trials x 3 seeds per configuration (minutes, not hours)
#   make results                        # regenerate results/RESULTS.md, ROBUSTNESS.md and the plots
# Training is CPU-only (multiprocessing + SB3/PyTorch on CPU). Wall-clock times on 64 cores are in
# checkpoints/*/meta.json and results/RESULTS.md (M5).
export MUJOCO_GL ?= egl
export OMP_NUM_THREADS ?= 1
PY ?= python
PROCS ?= 32
QUICK ?=
TRIALS := $(if $(QUICK),--trials 5,)
OUT := $(if $(QUICK),results/eval_quick,results/eval)
SRC := checkpoints/dex3_source_v3.pt
RKW := "mode": "chain", "contact_aware": true, "grasp_frame": true
C_FINAL := checkpoints/revo2_gf_ppo_s0
C_SEEDS := checkpoints/revo2_gf_ppo_s0 checkpoints/revo2_gf_ppo_s1 checkpoints/revo2_gf_ppo_s2
EVAL := $(PY) scripts/eval_policy.py --procs $(PROCS) $(TRIALS)

.PHONY: assignment2 setup third_party assets test spec render train-A train-C train-C-seeds distill-C eval-C-seeds \
        eval-A eval-B eval-C eval-ext validate results latency videos report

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

## ---- training (optional: every checkpoint below is released in checkpoints/) ----
train-A:      ## Stage 0: Dex3 source policy (BC + DAgger from the scripted expert)
	$(PY) scripts/train_source.py --mix takeover --mask arm_q,arm_qd --device cpu --out checkpoints/dex3_source_retrained.pt
train-C:      ## Stage C: ONE PPO residual run on the frozen source + grasp-frame retargeting (seed 0, about 2 h on 36 CPU envs)
	$(PY) scripts/train_residual.py --mode chain --contact-aware --grasp-frame --steps 10000000 --n-envs 36 --seed 0 --log-std -1.5 --out $(C_FINAL)
train-C-seeds: ## the same recipe for seeds 0, 1, 2 (the pooled method result)
	for s in 0 1 2; do $(PY) scripts/train_residual.py --mode chain --contact-aware --grasp-frame --steps 10000000 \
	  --n-envs 36 --seed $$s --log-std -1.5 --out checkpoints/revo2_gf_ppo_s$$s; done
distill-C:    ## side experiment, not the released Stage C: distil the 3 seeds into one network, about 15 min
	$(PY) scripts/distill_residual.py --teachers $(C_SEEDS) --out checkpoints/experiments/revo2_gf_ppo_distilled --rounds 8 --episodes 1000 --epochs 30 --procs $(PROCS)

## ---- evaluation: C1-C5 test matrix (configs/eval_matrix.yaml) ----
eval-A:       ## Stage A: Dex3 source on Dex3 hands
	$(EVAL) --agent source --hand dex3 --ckpt $(SRC) --label stageA --out $(OUT)/stageA.json
eval-B:       ## Stage B: frozen source + grasp-frame retargeting on Revo2, no training
	$(EVAL) --agent retarget --hand revo2 --ckpt $(SRC) --label stageB_grasp_frame --agent-kw '{$(RKW)}' --out $(OUT)/stageB_grasp_frame.json
eval-C:       ## Stage C: Stage B + the released residual network (seed 0)
	$(EVAL) --agent residual --hand revo2 --ckpt $(SRC) --label stageC_ppo_s0 \
	  --agent-kw '{"residual": "$(C_FINAL)", $(RKW)}' --out $(OUT)/stageC_ppo_s0.json
eval-C-seeds: ## Stage C seeds 1 and 2 (with eval-C: the pooled 3-seed result)
	for s in 1 2; do $(EVAL) --agent residual --hand revo2 --ckpt $(SRC) --label stageC_ppo_s$$s \
	  --agent-kw '{"residual": "checkpoints/revo2_gf_ppo_s'$$s'", $(RKW)}' --out $(OUT)/stageC_ppo_s$$s.json; done
eval-ext:     ## A, B, C on the extended held-out set C6-C12 (configs/heldout_extended.yaml)
	$(EVAL) --matrix configs/heldout_extended.yaml --agent source --hand dex3 --ckpt $(SRC) --label ext_stageA --out results/heldout_ext/stageA.json
	$(EVAL) --matrix configs/heldout_extended.yaml --agent retarget --hand revo2 --ckpt $(SRC) --label ext_stageB --agent-kw '{$(RKW)}' --out results/heldout_ext/stageB_grasp_frame.json
	$(EVAL) --matrix configs/heldout_extended.yaml --agent residual --hand revo2 --ckpt $(SRC) --label ext_stageC \
	  --agent-kw '{"residual": "$(C_FINAL)", $(RKW)}' --out results/heldout_ext/stageC_ppo_s0.json
validate:     ## model selection set (configs/validation.yaml), never the test matrix
	$(EVAL) --matrix configs/validation.yaml --agent residual --hand revo2 --ckpt $(SRC) --label val_stageC_s0 \
	  --agent-kw '{"residual": "$(C_FINAL)", $(RKW)}' --out results/validation/stageC_ppo_s0.json

## ---- reporting ----
results:      ## tables and plots from the saved evaluation files
	$(PY) scripts/make_results.py
	$(PY) scripts/plot_robustness.py
	$(PY) scripts/summarize_stageC.py
	$(PY) scripts/plot_stageC_ppo.py
	$(PY) scripts/make_model_card.py checkpoints/dex3_source_v3.pt results/eval/stageA.json
latency:      ## M4: per-step inference time
	$(PY) scripts/measure_latency.py
videos:       ## labeled A/B/C side-by-side videos, CPU rendering (keep LP_NUM_THREADS low on shared machines)
	LP_NUM_THREADS=1 $(PY) scripts/render_videos.py --set stages --n 3 --procs 16 \
	  --configs C1_nominal,C2_pose_shift,C3_physics_shift,C4_heldout_object,C5_heldout_pose,C6_heldout_ellipsoid,C7_heldout_thin_rod,C8_heldout_tall_plank,C9_heldout_pose_near,C10_heldout_pose_far,C11_heldout_pose_outer,C12_heldout_pose_inner
report:       ## architecture diagram + report/REPORT.pdf (pandoc + pdflatex)
	$(PY) scripts/make_architecture.py
	cd report && pandoc REPORT.md -f markdown -o REPORT.pdf --pdf-engine=pdflatex -H pdf_header.tex -V geometry:margin=1.6cm -V fontsize=10pt -V colorlinks=true --resource-path=.

assignment2:  ## Assignment 2 diagram + docs/ASSIGNMENT2.pdf (pipeline document, no code)
	$(PY) scripts/make_a2_architecture.py
	cd docs && pandoc ASSIGNMENT2.md -f markdown -o ASSIGNMENT2.pdf --pdf-engine=pdflatex -H ../report/pdf_header.tex -V geometry:margin=1.4cm -V fontsize=10pt -V colorlinks=true --resource-path=.
