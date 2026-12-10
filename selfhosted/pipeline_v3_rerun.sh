#!/bin/bash
# Re-runs the v3 evaluation that never started: gpt-oss-120b + glossary on spider_dev_ja (weave.init got a transient
# 503 from the W&B API at 2026-12-09 05:14 UTC; the other evaluations ran). Waits until pipeline_v3.sh has finished
# (it stops the model servers and uploads its results), serves gpt-oss-120b alone on the GPU, evaluates (up to 3
# attempts), and uploads the results and logs again. Ends with RERUN_DONE in every case (trap), for the watcher:
#   ssh demo@<ip> 'nohup bash ~/ja/repo/selfhosted/pipeline_v3_rerun.sh > ~/v3-rerun.log 2>&1 < /dev/null &'
#   selfhosted/watch_vm.sh demo@<ip> computeinstance-e00nde8vnrs7sawsy8 'RERUN_DONE' 5 '~/v3-rerun.log'
set -uo pipefail
trap 'echo RERUN_DONE' EXIT
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/bin/python ] && echo "$PWD/.venv/bin/python" || echo "$HOME/ja/.venv/bin/python")}
VLLM=${VLLM:-$HOME/vllm/.venv/bin/vllm}
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; echo "===== $(date +%T) exit=$rc $*"; return $rc; }

echo "$(date +%T) waiting for pipeline_v3.sh to finish"
while pgrep -f "[p]ipeline_v3\.sh" > /dev/null; do sleep 30; done
echo "$(date +%T) pipeline_v3 finished: $(tail -n 2 ~/v3.log | tr '\n' ' ')"

pkill -f "vllm serve"; sleep 20
nohup "$VLLM" serve openai/gpt-oss-120b --port 8001 --gpu-memory-utilization 0.90 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser openai > ~/vllm-large-rerun.log 2>&1 < /dev/null &
for _ in $(seq 1 90); do curl -sf localhost:8001/health >/dev/null && break; sleep 10; done
curl -sf localhost:8001/health >/dev/null || { echo "RERUN FAILED: large server"; tail -n 30 ~/vllm-large-rerun.log; exit 1; }

for attempt in 1 2 3; do
  step "$PY" scripts/run_eval.py --models vllm-gpt-oss-120b --glossary --split spider_dev_ja --concurrency 32 && break
  echo "attempt $attempt failed; retrying in 60 s"; sleep 60
done
pkill -f "vllm serve"

"$PY" - <<'PYEOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT, RESULTS, git_rev
logs = RESULTS / "logs"; logs.mkdir(exist_ok=True)
for f in ("v3.log", "v3-student.log", "v3-large.log", "vllm-large-v3.log", "vllm-small-v3.log", "v3-rerun.log",
          "vllm-large-rerun.log"):
    if (Path.home() / f).exists():
        shutil.copy(Path.home() / f, logs / f)
run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="results-upload", name="pipeline-results",
                 config={"git": git_rev(), "source": "pipeline_v3_rerun (gpt-oss-120b on spider_dev_ja)"})
art = wandb.Artifact("pipeline-results", type="results", metadata={"files": sorted(p.name for p in RESULTS.iterdir())})
art.add_dir(str(RESULTS)); run.log_artifact(art); run.finish()
PYEOF
echo "RERUN OK"
