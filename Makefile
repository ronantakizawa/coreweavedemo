# One command per reproduction step; README "Reproduce" explains the tiers. Needs uv (https://docs.astral.sh/uv/).
# PY: the project venv's interpreter; ?= lets the caller override it (make PY=python3 test).
PY ?= .venv/bin/python
# The targets name commands, not files, so make always runs them.
.PHONY: help setup data test results report demo v3-sources

# Prints the "## " text of every target line in this file.
help:           ## list the targets
	@grep -E '^[a-z0-9-]+:.*## ' Makefile | sed 's/:.*## /: /'

# A fresh .venv on Python 3.12 from requirements.lock, where every package is pinned (dependencies included), so
# every clone gets the same versions.
setup:          ## .venv with the exact package versions (Python 3.12)
	uv venv -p 3.12 .venv
	uv pip install --python $(PY) -r requirements.lock

# Offline and seeded, so it rebuilds the files the runs used (data/*.db and data/*.jsonl are not in git):
#   make_data.py: the factory and logistics databases, the question splits and sft-gold;
#   make_sft_v2.py --no-log: sft-gold-v2, without logging a W&B Artifact;
#   make_measure_examples.py --probe: v3.1's targeted examples and the factory probe.
data:           ## the synthetic databases, question splits and training data (deterministic, offline)
	$(PY) scripts/make_data.py
	$(PY) scripts/make_sft_v2.py --no-log
	$(PY) scripts/make_measure_examples.py --probe

# Runs `data` first, then each tests/test_*.py on its own; a failure prints the last 30 lines of that test's output
# and stops. CI runs this on every push (.github/workflows/offline-tests.yml).
test: data      ## offline tests: no API key, no network, no GPU
	@for t in tests/test_*.py; do \
	  echo "== $$t"; $(PY) $$t > .test.log 2>&1 || { tail -n 30 .test.log; rm -f .test.log; exit 1; }; \
	done; rm -f .test.log; echo "all tests passed"

# fetch_inputs.py: the Artifacts pipeline-results, lenient-rescore and gate-report into results/, and the v3 test
# sets (text2sql-tests-ja) into data/. Files already present are kept.
results:        ## the logged results and the v3 test sets from W&B (needs .env with read access to the project)
	$(PY) scripts/fetch_inputs.py results

# Runs `results` first. build_report.py --offline rebuilds results/report.md from those files with no W&B calls
# (training numbers left out); build_deck_report.py --dry-run checks the W&B Report's numbers and saves nothing.
report: results ## the full analysis rebuilt from the logged results -> results/report.md; the W&B Report's numbers checked
	$(PY) scripts/build_report.py --offline
	$(PY) scripts/build_deck_report.py --dry-run

# The Streamlit console (app/console.py), on localhost only; each question calls W&B Inference.
demo:           ## the live console on W&B Inference (needs .env and inference credits): http://localhost:8501
	$(PY) -m streamlit run app/console.py --server.address localhost

# build_mix.py's inputs except the BIRD databases: MultiSpider, BIRD dev's questions and the Spider databases into
# ~/v3src, our BIRD translation into results/translate/.
v3-sources:     ## the inputs of the v3 training mix (pipeline_v3.sh also fetches them when missing)
	$(PY) scripts/fetch_inputs.py v3-sources --dest $(HOME)/v3src
