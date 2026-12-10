#!/bin/bash
# The whole demo pipeline against self-hosted vLLM models (start them with selfhosted/serve_vllm.sh), logged to
# W&B and Weave. Order follows PLAN.md §5; the experiment rows are PLAN.md §4 with self-hosted models:
#   B1  large (gpt-oss-120b), base prompt          B2  large + glossary (3 trials)
#   B4  student (Qwen3-4B) + glossary (3 trials)    B4b student, no glossary (3 trials): the pre-training reference
#   S   student + LoRA SFT (train_sft_local.py), no glossary (3 trials), with the LLM-judge check
# A smoke test gates the full runs (PITFALLS #15): API errors or no tool use stops the pipeline.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
C=16   # same concurrency for every system (PITFALLS #12)
L=vllm-gpt-oss-120b; S=vllm-qwen3-4b; T=vllm-qwen3-4b-sft
# (the exit status is saved first: a $(date) in the same echo would reset $? to 0)
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; echo "===== $(date +%T) exit=$rc $*"; return $rc; }

# 1. Smoke test on 7 questions (one per category), logged to the dev project so the demo project stays clean.
step env WANDB_PROJECT="${WANDB_PROJECT:-ja-text2sql}-dev" JA_SQL_RESULTS=results-smoke \
  $PY scripts/run_eval.py --models $L,$S,$T --glossary --sample 7 --concurrency $C
$PY - <<'EOF' || { echo "SMOKE FAILED: fix the harness before the full runs"; exit 1; }
import glob, json, sys
bad = []
for f in sorted(glob.glob("results-smoke/*_t0.jsonl")):
    rs = [json.loads(line) for line in open(f, encoding="utf-8")]
    errs, tools = sum(r["api_error"] for r in rs), sum(r["tool_calls"] > 0 for r in rs)
    print(f"{f}: n={len(rs)} correct={sum(r['correct'] for r in rs)} api_errors={errs} with_tool_calls={tools} "
          f"truncated={sum(r['truncated'] for r in rs)} recovered={sum(r.get('recovered_tool_calls', 0) for r in rs)}")
    if errs > 1 or tools < len(rs) // 2:
        bad.append(f)
sys.exit(1 if bad else 0)
EOF

# 2. Benchmarks (B1, B2, B4, B4b, S). The judge check runs on S, which has the most failures to detect.
step $PY scripts/run_eval.py --models $L --concurrency $C
step $PY scripts/run_eval.py --models $L --glossary --trials 3 --concurrency $C
step $PY scripts/run_eval.py --models $S --glossary --trials 3 --concurrency $C
step $PY scripts/run_eval.py --models $S --trials 3 --concurrency $C
step $PY scripts/run_eval.py --models $T --trials 3 --concurrency $C --judge $L

# 3. Distillation data from the large model (verified-correct runs only). Data only: training on it comes later.
step $PY scripts/build_distill.py --teacher $L

# 4. Simulated production traffic through the cascade (student first, large model next, then an analyst),
#    then wrong and escalated turns become training data.
step $PY scripts/simulate_traffic.py --model $T --fallback $L --glossary --n 60
step $PY scripts/mine_failures.py

# 5. The decision: business table (+ sensitivity), cascade replay, paired tests, then the W&B Report.
step $PY scripts/business_report.py results/*_t0.jsonl --log
step $PY scripts/business_report.py results/*_t0.jsonl --volume 500 --max-wrong 0.02 --log
step $PY scripts/cascade_report.py --student results/$T-n3_t0.jsonl --large results/$L-glossary-n3_t0.jsonl --log
step $PY scripts/compare.py results/$S-n3_t0.jsonl results/$T-n3_t0.jsonl --log
step $PY scripts/compare.py results/$L-n3_t0.jsonl results/$L-glossary-n3_t0.jsonl --log
# why the student's SQL fails, from its Weave traces (and the large model's and the base model's, for comparison)
step $PY scripts/tool_errors.py $T-n3-t0 $L-glossary-n3-t0 $S-n3-t0
step $PY scripts/build_report.py

# 6. Everything in results/ (per-question records, traffic log, cascade table, report text) as one Artifact,
#    so nothing depends on this machine's disk (PITFALLS #26).
step $PY - <<'EOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT, RESULTS, git_rev
logs = RESULTS / "logs"
logs.mkdir(exist_ok=True)
for f in ("pipeline.log", "vllm-large.log", "vllm-small.log"):  # this run's console output and the server logs
    if (Path.home() / f).exists():
        shutil.copy(Path.home() / f, logs / f)
run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="results-upload", name="pipeline-results",
                 config={"git": git_rev(), "source": "selfhosted/pipeline_selfhosted.sh"})
art = wandb.Artifact("pipeline-results", type="results", metadata={"files": sorted(p.name for p in RESULTS.iterdir())})
art.add_dir(str(RESULTS))
run.log_artifact(art)
run.finish()
EOF
echo PIPELINE_DONE
