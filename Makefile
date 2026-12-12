# One command per step; the README's table says which ones need a W&B key and what they cost. Needs uv
# (https://docs.astral.sh/uv/).
# PY: the project venv's interpreter; ?= lets the caller override it (make PY=python3 test).
PY ?= .venv/bin/python
# The targets name commands, not files, so make always runs them.
.PHONY: help setup data test results report demo wandb-data v3-sources test-dbs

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

# fetch_inputs.py: the logged results into results/ and the v3 test sets into data/, from the project's W&B
# Artifacts when WANDB_ENTITY is set and readable, otherwise from the GitHub release. Files already present are kept.
results:        ## the logged results and the v3 test sets (no key needed: the GitHub release)
	$(PY) scripts/fetch_inputs.py results

# Runs `results` first. build_deck_report.py --dry-run recomputes every number the W&B Report states from those
# files and checks it against the report's text; it builds the report's blocks and saves nothing.
report: results ## check every number in the W&B Report against the logged results (no key needed)
	$(PY) scripts/build_deck_report.py --dry-run

# The Streamlit console (app/console.py), on localhost only; each question calls W&B Inference.
demo:           ## the live console on W&B Inference (needs .env and inference credits): http://localhost:8501
	$(PY) -m streamlit run app/console.py --server.address localhost

# log_data.py: the factory and logistics datasets as W&B Artifacts in your project, which later runs record as their
# inputs (lineage), and the factory test as a Weave Dataset. Run once, after `make data`.
wandb-data: data ## log the datasets to your W&B project (needs .env)
	$(PY) scripts/log_data.py

# build_mix.py's inputs except the databases: MultiSpider, BIRD dev's questions and the Spider zip into ~/v3src,
# our BIRD translation into results/translate/. Public sources, each checked against its SHA-256.
v3-sources:     ## the inputs of the v3 training mix (public; no key needed)
	$(PY) scripts/fetch_inputs.py v3-sources --dest $(HOME)/v3src

# The Spider and BIRD databases the v3 test sets run on, into ~/v3db (1.7 GB); set V3DB=~/v3db in .env. Runs `results`
# first, to check that every database the test sets name arrived. For build_mix.py, add every database:
# $(PY) scripts/fetch_inputs.py test-dbs --all (35 GB).
test-dbs: results ## the databases of the Spider and BIRD test sets (public; 1.7 GB)
	$(PY) scripts/fetch_inputs.py test-dbs --dest $(HOME)/v3db --src $(HOME)/v3src
