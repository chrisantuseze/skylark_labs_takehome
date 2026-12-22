# One target per pipeline stage. Run inside the `skylark` conda env.
export MUJOCO_GL ?= egl
PY ?= python

.PHONY: setup third_party assets test spec render
setup:        ## create conda env
	conda env create -f environment.yml || conda env update -f environment.yml
third_party:  ## clone pinned upstream repos
	bash scripts/fetch_third_party.sh
assets: third_party  ## build G1+Dex3 and G1+Revo2 MJCF
	$(PY) scripts/build_assets.py
test: assets
	$(PY) -m pytest -q tests
spec: assets  ## requirement 1.1 spec table -> results/hand_spec.md
	$(PY) scripts/dump_hand_spec.py
render: assets
	$(PY) scripts/render_hands.py
# Later stages (added as implemented): stage0, eval-A, eval-B, train-C, eval-C, videos, report
