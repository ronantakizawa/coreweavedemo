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
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
: "${V3DB:?set V3DB to the local copy of the test databases}"
export V3DB
FT=sft-qwen38-27b BASE=qwen3.8-27b BIG=gpt-oss-120b G=-glossary-n3
CONC=${CONC:-6}
R=results L=results/lenient
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || echo "===== exit=$rc $*"; return $rc; }
ev() { step $PY scripts/run_eval.py --skip-done "$@" || { sleep 60; step $PY scripts/run_eval.py --skip-done "$@"; }; }
f() { echo "$R/$1_t${2:-0}.jsonl"; }

# 0. one request per model: stop on 402 (no Inference credit) or a missing preset
step $PY - $FT $BASE $BIG $BASE-think <<'EOF' || exit 1
import asyncio, sys
sys.path[:0] = ["scripts", "src"]
from _common import WEAVE_PROJECT  # loads .env
from ja_sql.agent import make_client, provider_for
from ja_sql.models import presets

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

async def main() -> bool:
    return all(await asyncio.gather(*(ping(k) for k in sys.argv[1:])))

sys.exit(0 if asyncio.run(main()) else 1)
EOF

# 1. the factory test
ev --models $FT,$BIG --glossary --trials 3 --concurrency $CONC
ev --models $BASE --glossary --trials 3 --concurrency $CONC --judge $BIG
ev --models $BIG --concurrency $CONC
ev --models $BASE-think --glossary --concurrency $CONC
# 2. the probe
ev --models $FT --glossary --split factory_probe --trials 3 --concurrency $CONC
# 3. the unseen databases and the flagged BIRD dev questions
for s in manufacturing_ja spider_dev_ja bird_dev_ja bird_dev_ja_flagged; do
  ev --models $FT,$BASE,$BIG --glossary --split $s --concurrency $CONC
done

# 4. analysis
step $PY scripts/rescore_lenient.py \
  $R/{$FT,$BASE,$BIG}$G-{manufacturing_ja,spider_dev_ja,bird_dev_ja,bird_dev_ja_flagged}_t0.jsonl --db-root "$V3DB" --log
for t in 0 1 2; do
  step $PY scripts/compare.py "$(f $BIG$G $t)" "$(f $FT$G $t)" $([ $t -eq 0 ] && echo --log)
  step $PY scripts/cascade_report.py --student "$(f $FT$G $t)" --large "$(f $BIG$G $t)" \
    --out "$R/cascade_ft_t$t.json" --name "cascade-ft-t$t" --log
done
for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
  step $PY scripts/compare.py "$L/$BIG$G-${s}_t0.jsonl" "$L/$FT$G-${s}_t0.jsonl" --log --tag lenient
done
step $PY scripts/business_report.py $(f $FT$G 0) $(f $FT$G 1) $(f $FT$G 2) $(f $BIG$G 0) $(f $BIG$G 1) $(f $BIG$G 2) --log

# 5. version results/ (make results restores it)
step $PY scripts/log_results.py --note "CoreWeave serverless reruns (pipeline_coreweave.sh)"
echo "COREWEAVE_DONE $(date +%T)"
