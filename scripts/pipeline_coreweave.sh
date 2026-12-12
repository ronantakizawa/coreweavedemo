#!/bin/bash
# Every evaluation behind the W&B Report, run from the Mac against CoreWeave's Serverless Inference: gpt-oss-120b,
# the untrained Qwen3.8-27B and its LoRA from Serverless SFT (train_sft_serverless.py), served under its W&B Artifact
# name. No GPU of our own: traces and runs go straight to W&B, and results/ is versioned as the Artifact
# pipeline-results. Serverless Inference needs credit; with a $0 allowance every call returns 402, so step 0 checks
# one request per model first.
#
# What it runs (3 samples a question; glossary on unless noted):
#   factory_eval (117 questions): fine-tuned, untrained and gpt-oss-120b, 3 runs each; the untrained model with the
#     LLM judge (gpt-oss-120b), since it has the most wrong answers to detect; gpt-oss-120b without the glossary, 1 run;
#     the untrained model with thinking on (the Qwen presets ask for it off, as our vLLM served them), 1 run
#   factory_probe (27 new phrasings): fine-tuned, 3 runs
#   manufacturing_ja, spider_dev_ja, bird_dev_ja, bird_dev_ja_flagged: the three models, 1 run each
# then the lenient rescoring, the paired tests, the cascades and the business report.
#
# Usage: V3DB=~/v3db scripts/pipeline_coreweave.sh [> results/logs/coreweave.log 2>&1]
#   V3DB: the test databases (BIRD dev, works_cycles, beer_factory, Spider dev); CONC: concurrent questions (6).
#   Serverless Inference allows 20 requests in flight per user and model, and each question runs its 3 samples at
#   once: 6 questions stay under it (the LoRA counts against its base model's limit).
# Resumable: a stopped run starts again where it stopped, since every evaluation skips a trial whose results file
# already has every question (run_eval.py --skip-done). To redo one, move its results file aside first.

# -u: an unset variable is an error; pipefail: a pipeline fails when any command in it fails. There is no -e: a
# failed step is logged (exit=N) and the rest still runs; a rerun skips the evaluations already done.
set -uo pipefail
# run from the repo root, wherever the script is called from
cd "$(dirname "$0")/.."
# the project venv (make setup), with the pinned package versions
PY=.venv/bin/python
# Stop at once without V3DB. It is exported because the v3 test sets hold the database paths of the machine that
# built them, and run_eval.py resolves those under V3DB (ja_sql.agent.db_path).
: "${V3DB:?set V3DB to the local copy of the test databases}"
export V3DB
# Presets in src/ja_sql/models.py: the fine-tuned LoRA, its untrained base model and the large model. G is the suffix
# run_eval.py gives a run with the glossary and 3 samples, so "$FT$G" names the fine-tuned model's results files.
FT=sft-qwen38-27b BASE=qwen3.8-27b BIG=gpt-oss-120b G=-glossary-n3
CONC=${CONC:-6}
# run_eval.py's results, and rescore_lenient.py's re-scored copies
R=results L=results/lenient
# step CMD...: print a timestamped header, run CMD, log a nonzero exit code and return it. The exit code is saved
# right after CMD runs: anything run in between (even the $(date) inside an echo) would reset $?.
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || echo "===== exit=$rc $*"; return $rc; }
# ev ARGS...: one run_eval.py command; if it fails (say, a transient API or W&B error), wait a minute and try once
# more. --skip-done makes the second try skip the trials the first one finished.
ev() { step $PY scripts/run_eval.py --skip-done "$@" || { sleep 60; step $PY scripts/run_eval.py --skip-done "$@"; }; }
# f NAME [TRIAL]: the results file of a run, results/NAME_tTRIAL.jsonl (trial 0 by default)
f() { echo "$R/$1_t${2:-0}.jsonl"; }

# 0. one request per model: stop on 402 (no Inference credit) or a missing preset
# "python -" reads the program from the here-document below, with the four preset names as its arguments; if any
# model fails, `|| exit 1` ends the pipeline before hours of evaluations start.
step $PY - $FT $BASE $BIG $BASE-think <<'EOF' || exit 1
import asyncio, sys
# the working directory is the repo root (cd above): scripts/ and src/ go first on the import path
sys.path[:0] = ["scripts", "src"]
from _common import WEAVE_PROJECT  # loads .env
from ja_sql.agent import make_client, provider_for
from ja_sql.models import presets

# one 16-token chat request: checks the API key, the credit, the model ID, and that the LoRA is served
async def ping(key: str) -> bool:
    cfg = presets().get(key)
    if cfg is None:
        print(f"{key}: no such preset (src/ja_sql/models.py)")
        return False
    client = make_client(cfg["base_url"], cfg.get("api_key_env", "WANDB_API_KEY"),
                         project=WEAVE_PROJECT if provider_for(cfg["base_url"]) == "wandb" else None)
    try:
        await client.chat.completions.create(model=cfg["model_name"], max_completion_tokens=16,
                                             messages=[{"role": "user", "content": "ping"}])
        print(f"{key}: ok")
        return True
    except Exception as e:  # noqa: BLE001 - report every failure, then stop
        print(f"{key}: {type(e).__name__}: {str(e)[:200]}")
        return False

# all models at once; every failure is printed before the exit code says whether all of them answered
async def main() -> bool:
    return all(await asyncio.gather(*(ping(k) for k in sys.argv[1:])))

sys.exit(0 if asyncio.run(main()) else 1)
EOF

# 1. the factory test
# the fine-tuned model, then gpt-oss-120b (one model at a time), 3 trials each
ev --models $FT,$BIG --glossary --trials 3 --concurrency $CONC
# the untrained base; gpt-oss-120b also judges each answer, so the judge's precision and recall are measured
ev --models $BASE --glossary --trials 3 --concurrency $CONC --judge $BIG
# gpt-oss-120b without the glossary: what the glossary adds
ev --models $BIG --concurrency $CONC
# the base with thinking on: does reasoning do what the fine-tuning does?
ev --models $BASE-think --glossary --concurrency $CONC
# 2. the probe
# the fine-tuned model only: the probe checks that the v3.1 fix holds in phrasings never seen (make_measure_examples.py)
ev --models $FT --glossary --split factory_probe --trials 3 --concurrency $CONC
# 3. the unseen databases and the flagged BIRD dev questions
for s in manufacturing_ja spider_dev_ja bird_dev_ja bird_dev_ja_flagged; do
  ev --models $FT,$BASE,$BIG --glossary --split $s --concurrency $CONC
done

# 4. analysis
# Lenient rescoring of the 12 real-database runs (3 models x 4 test sets, listed by brace expansion): an answer also
# counts when its result contains the gold result. It runs SQL again, hence --db-root.
step $PY scripts/rescore_lenient.py \
  $R/{$FT,$BASE,$BIG}$G-{manufacturing_ja,spider_dev_ja,bird_dev_ja,bird_dev_ja_flagged}_t0.jsonl --db-root "$V3DB" --log
# Per factory trial: the paired test of gpt-oss-120b (A) vs the fine-tuned model (B) on the same questions (logged
# to W&B for trial 0 only), and the cascade fine-tuned -> gpt-oss-120b -> analyst, replayed from those two runs.
for t in 0 1 2; do
  step $PY scripts/compare.py "$(f $BIG$G $t)" "$(f $FT$G $t)" $([ $t -eq 0 ] && echo --log)
  step $PY scripts/cascade_report.py --student "$(f $FT$G $t)" --large "$(f $BIG$G $t)" \
    --out "$R/cascade_ft_t$t.json" --name "cascade-ft-t$t" --log
done
# the same paired test on the lenient scores of three of the real-database test sets
for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
  step $PY scripts/compare.py "$L/$BIG$G-${s}_t0.jsonl" "$L/$FT$G-${s}_t0.jsonl" --log --tag lenient
done
# the business table (automation, wrong answers, cost, monthly saving) for the 3 factory trials of both models
step $PY scripts/business_report.py $(f $FT$G 0) $(f $FT$G 1) $(f $FT$G 2) $(f $BIG$G 0) $(f $BIG$G 1) $(f $BIG$G 2) --log

# 5. version results/ (make results restores it)
step $PY scripts/log_results.py --note "CoreWeave serverless reruns (pipeline_coreweave.sh)"
# the end marker, for anyone watching the log
echo "COREWEAVE_DONE $(date +%T)"
