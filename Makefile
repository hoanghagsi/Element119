# Element119: common tasks. Run `make help` for the list.
PYTHON ?= python
export PYTHONPATH := $(CURDIR)/src
export MPLBACKEND := Agg
export OMP_NUM_THREADS ?= 1

.PHONY: help setup unpack test test-fast verify verify-full prediction checks beampool score paper external spin spin-summary clean

help:          ## show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup:         ## install the package and the test tools into the active environment
	$(PYTHON) -m pip install -e ".[test]"

unpack:        ## decompress the stored results and check them against results/MANIFEST.sha256
	$(PYTHON) scripts/unpack_results.py

test: unpack   ## run the full test suite (about 2 min)
	$(PYTHON) -m pytest

test-fast: unpack  ## run the tests that do not rerun the prediction code
	$(PYTHON) -m pytest -m "not slow"

verify: unpack ## check the frozen prediction (SHA-256) and regenerate the paper inputs from the stored results
	$(PYTHON) scripts/verify_prediction.py

verify-full: unpack  ## as verify, plus the full posterior predictive of all reactions (~2 min)
	$(PYTHON) scripts/verify_prediction.py --full

prediction: unpack  ## regenerate the paper inputs from the stored results into build/prereg (compare with paper/)
	$(PYTHON) -m shesim.prereg --date 2026-12-13 --out build/prereg

checks: unpack external  ## recompute the count-based test and the checks of the prediction (results/calib/pcnprior_v2/prereg_checks*, ~2 min)
	$(PYTHON) -m shesim.prereg_checks

beampool: unpack  ## beam-level pooling of the random effect (results/calib/pcnprior_v2/prereg_beampool.json, ~5 min)
	$(PYTHON) -m shesim.prereg_checks beampool

score: unpack  ## score a reported experiment, e.g. make score ARGS="--events 0 --pmua 2 --days 100"
	$(PYTHON) -m shesim.prereg_checks score $(ARGS)

paper:         ## build paper/prereg_50Ti249Bk/main.pdf from the committed inputs (needs pdflatex)
	cd paper/prereg_50Ti249Bk && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex | grep -a "Output written"

external:      ## download the third-party tables and codes listed in data/external/SOURCES.tsv
	$(PYTHON) scripts/fetch_external.py

spin: external  ## recompute the J^pi validation and the decay-chain spins (results/spin, ~2 min)
	$(PYTHON) -m shesim.spin_ws

spin-summary: unpack external  ## scores and chain-head J^pi of the refitted model from the stored fits (results/spin/fit_summary.json)
	$(PYTHON) -m shesim.spin_fit --summary

clean:         ## remove decompressed results, LaTeX by-products and caches
	git clean -fdX results paper build
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
