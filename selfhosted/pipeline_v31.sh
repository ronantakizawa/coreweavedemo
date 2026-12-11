#!/bin/bash
# v3.1: v3's training mix plus 42 targeted logistics examples (x5) where the measure the question names, not its
# phrasing, decides the table (make_measure_examples.py; W&B Artifact sft-mix-v3.1). Same model, settings and seed as
# v3. Then, with only the 4B served (the large model's results on the same questions are reused from pipeline_v3):
#   - v3.1 on the factory test (3 runs) and on the three real-database tests (one run each), glossary on;
#   - v3 and v3.1 on the measure probe (factory database; phrasings in neither the training data nor the factory
#     test; 3 runs each), to see whether the fix generalizes beyond the two diagnosed questions.
# Needs on the VM (ja-sql-gpu-cu13): pipeline_v3's test databases (~/v3db) and test sets (data/*_ja.jsonl), the v3
# adapter, ~/ja/.venv, ~/vllm/.venv, ~/train/.venv; from the Mac the repo, including data/factory_probe.jsonl:
#   rsync (as in pipeline_v3.sh), then
#   ssh demo@<ip> 'nohup bash ~/ja/repo/selfhosted/pipeline_v31.sh > ~/v31.log 2>&1 < /dev/null &'
#   selfhosted/watch_vm.sh demo@<ip> computeinstance-e00nde8vnrs7sawsy8 'V31_DONE' 2 '~/v31.log'
# Ends with V31_DONE in every case (trap), so the watcher can stop the VM.
set -uo pipefail
trap 'echo V31_DONE' EXIT
# Paths: the repo is this script's parent folder; each environment can be overridden (README, Reproduce, tier 2).
# Defaults: the project venv (make setup), else ~/ja/.venv as on our VM; the training and vLLM venvs in ~/train, ~/vllm.
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/bin/python ] && echo "$PWD/.venv/bin/python" || echo "$HOME/ja/.venv/bin/python")}
TRAIN_PY=${TRAIN_PY:-$HOME/train/.venv/bin/python}
VLLM=${VLLM:-$HOME/vllm/.venv/bin/vllm}
NAME=local-Qwen3-4B-Instruct-2507-r8-nockpt-mix-v3.1-s0
V3=~/adapters/local-Qwen3-4B-Instruct-2507-r8-nockpt-mix-v3-s0
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; echo "===== $(date +%T) exit=$rc $*"; return $rc; }
fail() { echo "V31 FAILED: $*"; exit 1; }
# an adapter from its W&B model Artifact, when this machine doesn't have it (fetch_adapter <run name> <folder>)
fetch_adapter() {
  [ -f "$2/adapter_config.json" ] && return 0
  "$PY" - "$1" "$2" <<'PYEOF'
import sys
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT
wandb.Api(timeout=120).artifact(f"{ENTITY}/{PROJECT}/adapter-{sys.argv[1]}:latest").download(root=sys.argv[2])
PYEOF
}
# an evaluation that fails (e.g. a transient W&B error at start-up) is tried once more
ev() { step "$PY" scripts/run_eval.py "$@" || { sleep 30; step "$PY" scripts/run_eval.py "$@"; }; }

# --- checks before any GPU time is spent
fetch_adapter "$(basename "$V3")" "$V3" || fail "v3 adapter: not on disk, not in W&B ($V3)"
for f in data/factory_eval.jsonl data/factory_probe.jsonl data/manufacturing_ja.jsonl data/spider_dev_ja.jsonl \
         data/bird_dev_ja.jsonl; do
  [ -s "$f" ] || fail "missing $f"
done
"$TRAIN_PY" -c "import torch, transformers, peft, datasets" || fail "no training env at $TRAIN_PY"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

# --- train, exactly as v3 (pipeline_v3.sh step 3)
step env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$TRAIN_PY" selfhosted/train_sft_local.py \
  --data sft-mix-v3.1:latest --lora-r 8 --no-grad-ckpt --seed 0 --batch 4 --max-len 3072 --epochs 1 --eval-steps 250 \
  --group-by-length --keep-last || fail "training"
V31=$("$PY" - "$NAME" <<'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT
api = wandb.Api(timeout=60)
run = max((r for r in api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": sys.argv[1], "state": "finished"})),
          key=lambda r: r.created_at)
art = next(a for a in run.logged_artifacts() if a.type == "model")
folder = Path.home() / "adapters" / run.name
art.download(root=str(folder))
print(folder)
PYEOF
) || fail "no v3.1 adapter"
[ -f "$V31/adapter_config.json" ] || fail "v3.1 adapter folder incomplete: $V31"
echo "adapters: v3 $V3 | v3.1 $V31"

# --- serve the 4B alone on the GPU, with both adapters
pkill -f "[v]llm serve"; sleep 10
nohup "$VLLM" serve Qwen/Qwen3-4B-Instruct-2507 --port 8002 --gpu-memory-utilization 0.85 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes --enable-lora --max-lora-rank 32 --max-loras 2 \
  --lora-modules "qwen3-4b-sft-v3=$V3" "qwen3-4b-sft-v3-1=$V31" > ~/vllm-v31.log 2>&1 < /dev/null &
for _ in $(seq 1 90); do curl -sf localhost:8002/health >/dev/null && break; sleep 10; done
curl -sf localhost:8002/health >/dev/null || { tail -n 30 ~/vllm-v31.log; fail "student server"; }

# --- evaluations, one after another (the 4B alone is quick)
ev --models vllm-qwen3-4b-sft-v3-1 --glossary --trials 3 --concurrency 32
ev --models vllm-qwen3-4b-sft-v3-1,vllm-qwen3-4b-sft-v3 --glossary --split factory_probe --trials 3 --concurrency 32
for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
  ev --models vllm-qwen3-4b-sft-v3-1 --glossary --split "$s" --concurrency 32
done
pkill -f "[v]llm serve"

# --- logs and results to W&B
"$PY" - <<'PYEOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT, RESULTS, git_rev
logs = RESULTS / "logs"; logs.mkdir(exist_ok=True)
for f in ("v31.log", "vllm-v31.log"):
    if (Path.home() / f).exists():
        shutil.copy(Path.home() / f, logs / f)
run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="results-upload", name="pipeline-results",
                 config={"git": git_rev(), "source": "pipeline_v31 (measure-vs-phrasing fix)"})
art = wandb.Artifact("pipeline-results", type="results", metadata={"files": sorted(p.name for p in RESULTS.iterdir())})
art.add_dir(str(RESULTS)); run.log_artifact(art); run.finish()
PYEOF
echo "V31 OK"
