# One command per reproduction step; README "Reproduce" explains the tiers. Needs uv (https://docs.astral.sh/uv/).
PY ?= .venv/bin/python
.PHONY: help setup data test results report demo v3-sources

help:           ## list the targets
	@grep -E '^[a-z0-9-]+:.*## ' Makefile | sed 's/:.*## /: /'

setup:          ## .venv with the exact package versions (Python 3.12)
	uv venv -p 3.12 .venv
	uv pip install --python $(PY) -r requirements.lock

data:           ## the synthetic databases, question splits and training data (deterministic, offline)
	$(PY) scripts/make_data.py
	$(PY) scripts/make_sft_v2.py --no-log
	$(PY) scripts/make_measure_examples.py --probe

test: data      ## offline tests: no API key, no network, no GPU
	@for t in tests/test_*.py; do \
	  echo "== $$t"; $(PY) $$t > .test.log 2>&1 || { tail -n 30 .test.log; rm -f .test.log; exit 1; }; \
	done; rm -f .test.log; echo "all tests passed"

results:        ## the logged results and the v3 test sets from W&B (needs .env with read access to the project)
	$(PY) scripts/fetch_inputs.py results

report: results ## the full analysis rebuilt from the logged results -> results/report.md; the W&B Report's numbers checked
	$(PY) scripts/build_report.py --offline
	$(PY) scripts/build_deck_report.py --dry-run

demo:           ## the live console on W&B Inference (needs .env and inference credits): http://localhost:8501
	$(PY) -m streamlit run app/console.py --server.address localhost

v3-sources:     ## the inputs of the v3 training mix (pipeline_v3.sh also fetches them when missing)
	$(PY) scripts/fetch_inputs.py v3-sources --dest $(HOME)/v3src
