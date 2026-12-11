#!/bin/bash
# The data-fix experiment (S2) on a self-hosted GPU, one variable against the rank-8 student (vllm-qwen3-4b-sft-r8,
# adapter local-Qwen3-4B-Instruct-2507-r8-nockpt-s0): the same Qwen3-4B, rank-8 LoRA, seed 0, no gradient
# checkpointing and hyperparameters, trained on sft-gold-v2 (varied table aliases and failed-query recoveries,
# scripts/make_sft_v2.py) instead of sft-gold.
#   1. train rank 8, seed 0, no gradient checkpointing, on sft-gold-v2      (~2 min on an H200)
#   2. serve Qwen3-4B with the v1 and v2 rank-8 adapters
#   3. evaluate (3 runs each, 117 questions): v2; v2 + glossary; v1 + glossary (the missing cell). With the first
#      pipeline's runs this fills every rank-8 cell: {base, v1, v2} x {without, with the glossary}
#   4. paired tests: v2 vs v1 (the data fix), v2 + glossary vs v1 + glossary (the data fix with the glossary),
#      v2 + glossary vs v2 (the glossary); SQL failure analysis
#   5. W&B Report, results Artifact
# Needs: the v1 rank-8 adapter in ~/adapters and the first pipeline's results in ~/ja/repo/results (both on the
# ja-sql-gpu-cu13 disk), ~/ja/.venv, ~/vllm/.venv, ~/train/.venv. The VM has no GitHub access, so copy the repo from the Mac (this
# keeps the VM's .env and results), start the run, and watch it from the Mac:
#   rsync -az --exclude .venv --exclude 'results*' --exclude runs --exclude wandb --exclude __pycache__ \
#     --exclude .env --exclude presets.local.json --exclude artifacts ./ demo@<ip>:~/ja/repo/
#   ssh demo@<ip> 'nohup bash ~/ja/repo/selfhosted/pipeline_s2.sh > ~/s2.log 2>&1 < /dev/null &'
#   selfhosted/watch_vm.sh demo@<ip> computeinstance-e00nde8vnrs7sawsy8 'S2_DONE' 2 '~/s2.log'
# Log: ~/s2.log. Ends with S2_DONE in every case (trap), so the Mac watcher (selfhosted/watch_vm.sh) can stop the VM.
set -uo pipefail
trap 'echo S2_DONE' EXIT
cd ~/ja/repo
PY=~/ja/.venv/bin/python
# training runs in its own env with v1's exact versions (README, own-GPU setup: torch 2.11.0+cu128, then
# requirements.lock + selfhosted/requirements-local-gpu.txt); the serving VM's ~/ja/.venv has no torch
TRAIN_PY=${TRAIN_PY:-$HOME/train/.venv/bin/python}
# (the exit status is saved first: a $(date) in the same echo would reset $? to 0)
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; echo "===== $(date +%T) exit=$rc $*"; return $rc; }

# the exact v1 rank-8 adapter and results of the first evaluation (results/logs/vllm-small2.log); checked before any
# GPU time is spent
R8=~/adapters/local-Qwen3-4B-Instruct-2507-r8-nockpt-s0
[ -d "$R8" ] || { echo "S2 FAILED: v1 adapter folder missing: $R8"; exit 1; }
"$TRAIN_PY" -c "import torch, transformers, peft, datasets" ||
  { echo "S2 FAILED: no training env at $TRAIN_PY (README, own-GPU setup)"; exit 1; }
for f in vllm-qwen3-4b-sft-r8-n3_t0 vllm-qwen3-4b-n3_t0 vllm-qwen3-4b-glossary-n3_t0; do
  [ -f "results/$f.jsonl" ] || { echo "S2 FAILED: first-pipeline result missing: results/$f.jsonl"; exit 1; }
done

step $TRAIN_PY selfhosted/train_sft_local.py --data sft-gold-v2:latest --lora-r 8 --no-grad-ckpt --seed 0 ||
  { echo "S2 FAILED: training"; exit 1; }
V2=$($PY - <<'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT
api = wandb.Api(timeout=60)
run = max((r for r in api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": "local-Qwen3-4B-Instruct-2507-r8-nockpt-v2-s0",
                                                               "state": "finished"})), key=lambda r: r.created_at)
art = next(a for a in run.logged_artifacts() if a.type == "model")
folder = Path.home() / "adapters" / run.name
art.download(root=str(folder))
print(folder)
PYEOF
) || { echo "S2 FAILED: no v2 adapter"; exit 1; }
[ -d "$V2" ] || { echo "S2 FAILED: v2 adapter folder missing: $V2"; exit 1; }
echo "adapters: v1 r8 $R8 | v2 r8 $V2"

pkill -f "vllm serve" ; sleep 20
nohup ~/vllm/.venv/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8002 --gpu-memory-utilization 0.85 \
  --max-model-len 16384 --enable-auto-tool-choice --tool-call-parser hermes --enable-lora --max-lora-rank 32 \
  --max-loras 2 --lora-modules "qwen3-4b-sft-r8=$R8" "qwen3-4b-sft-v2=$V2" \
  > ~/vllm-s2.log 2>&1 < /dev/null &
for _ in $(seq 1 90); do curl -sf localhost:8002/health >/dev/null && break; sleep 10; done
curl -sf localhost:8002/health >/dev/null || { echo "S2 FAILED: student server"; tail -n 30 ~/vllm-s2.log; exit 1; }

step $PY scripts/run_eval.py --models vllm-qwen3-4b-sft-v2 --trials 3 --concurrency 16
step $PY scripts/run_eval.py --models vllm-qwen3-4b-sft-v2 --glossary --trials 3 --concurrency 16
step $PY scripts/run_eval.py --models vllm-qwen3-4b-sft-r8 --glossary --trials 3 --concurrency 16
step $PY scripts/compare.py results/vllm-qwen3-4b-sft-r8-n3_t0.jsonl results/vllm-qwen3-4b-sft-v2-n3_t0.jsonl --log
step $PY scripts/compare.py results/vllm-qwen3-4b-sft-r8-glossary-n3_t0.jsonl \
  results/vllm-qwen3-4b-sft-v2-glossary-n3_t0.jsonl --log
step $PY scripts/compare.py results/vllm-qwen3-4b-sft-v2-n3_t0.jsonl results/vllm-qwen3-4b-sft-v2-glossary-n3_t0.jsonl --log
step $PY scripts/tool_errors.py vllm-qwen3-4b-sft-n3-t0 vllm-qwen3-4b-sft-r8-n3-t0 vllm-qwen3-4b-sft-v2-n3-t0 \
  vllm-qwen3-4b-sft-v2-glossary-n3-t0 vllm-qwen3-4b-n3-t0 vllm-gpt-oss-120b-glossary-n3-t0
step $PY scripts/business_report.py results/*_t0.jsonl --log
step $PY scripts/build_report.py
pkill -f "vllm serve"

$PY - <<'PYEOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT, RESULTS, git_rev
logs = RESULTS / "logs"; logs.mkdir(exist_ok=True)
for f in ("s2.log", "vllm-s2.log"):
    if (Path.home() / f).exists():
        shutil.copy(Path.home() / f, logs / f)
run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="results-upload", name="pipeline-results",
                 config={"git": git_rev(), "source": "pipeline_s2 (data fix)"})
art = wandb.Artifact("pipeline-results", type="results", metadata={"files": sorted(p.name for p in RESULTS.iterdir())})
art.add_dir(str(RESULTS)); run.log_artifact(art); run.finish()
PYEOF
