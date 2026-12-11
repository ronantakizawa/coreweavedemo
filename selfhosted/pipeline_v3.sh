#!/bin/bash
# v3 on a self-hosted H200: the same Qwen3-4B student (rank-8 LoRA, seed 0, no gradient checkpointing), trained on
# real text-to-SQL data instead of our generator's, then tested on databases it has never seen.
#   1. databases: Spider (official zip, copied from the Mac), BIRD train and dev (Hugging Face mirror
#      prem-research/birdbench)
#   2. scripts/build_mix.py: training mix sft-mix-v3 (Spider in MultiSpider's human Japanese, BIRD in our Japanese
#      minus the two manufacturing databases, the fiscal-calendar examples x5; glossary in every system prompt) and
#      the test sets text2sql-tests-ja (manufacturing_ja, spider_dev_ja, bird_dev_ja); both W&B Artifacts
#   3. train 1 epoch, examples batched by length (~1 h on an H200)
#   4. serve the student (base, v2 and v3 adapters) and gpt-oss-120b on the one GPU
#   5. evaluate, two chains in parallel (vote of 3 everywhere, every run a W&B run + Weave evaluation):
#        student chain: v3 + glossary on the factory test (3 runs); v3 + glossary and base 4B + glossary on the
#                       three new tests; v2 on the manufacturing test (does the generator-trained model transfer?)
#        large chain:   gpt-oss-120b + glossary on the three new tests
#   6. logs and results to W&B (the Mac watcher then forwards the GPU telemetry and VM logs)
# Paired tests, cascade replays and the report run on the Mac afterwards (no GPU needed).
#
# Needs on the VM (ja-sql-gpu-cu13): ~/ja/.venv, ~/vllm/.venv, ~/train/.venv, the v2 adapter in ~/adapters, and from
# the Mac (the VM has no GitHub access):
#   rsync -az --exclude .venv --exclude 'results*' --exclude runs --exclude wandb --exclude __pycache__ \
#     --exclude .env --exclude presets.local.json --exclude artifacts ./ demo@<ip>:~/ja/repo/
#   (the inputs are fetched here when missing: scripts/fetch_inputs.py v3-sources -> ~/v3src and results/translate/)
#   ssh demo@<ip> 'nohup bash ~/ja/repo/selfhosted/pipeline_v3.sh > ~/v3.log 2>&1 < /dev/null &'
#   selfhosted/watch_vm.sh demo@<ip> computeinstance-e00nde8vnrs7sawsy8 'V3_DONE' 5 '~/v3.log' '~/v3-student.log' '~/v3-large.log'
# Ends with V3_DONE in every case (trap), so the watcher can stop the VM.
# FROM=3 bash pipeline_v3.sh resumes at training (steps 1-2 done: databases on disk, sft-mix-v3 logged).
set -uo pipefail
trap 'echo V3_DONE' EXIT
# Paths: the repo is this script's parent folder; each environment can be overridden (README, Reproduce, tier 2).
# Defaults: the project venv (make setup), else ~/ja/.venv as on our VM; the training and vLLM venvs in ~/train, ~/vllm.
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/bin/python ] && echo "$PWD/.venv/bin/python" || echo "$HOME/ja/.venv/bin/python")}
TRAIN_PY=${TRAIN_PY:-$HOME/train/.venv/bin/python}
VLLM=${VLLM:-$HOME/vllm/.venv/bin/vllm}
SRC=${SRC:-$HOME/v3src}
DB=${V3DB:-$HOME/v3db}
NAME=local-Qwen3-4B-Instruct-2507-r8-nockpt-mix-v3-s0
V2=~/adapters/local-Qwen3-4B-Instruct-2507-r8-nockpt-v2-s0
FROM=${FROM:-1}
# (the exit status is saved first: a $(date) in the same echo would reset $? to 0)
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; echo "===== $(date +%T) exit=$rc $*"; return $rc; }
fail() { echo "V3 FAILED: $*"; exit 1; }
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

# --- inputs (the exact versions v3 used: W&B Artifacts text2sql-sources and bird-ja, the official Spider zip)
"$PY" -c "import gdown, sqlglot" 2>/dev/null ||
  ~/.local/bin/uv pip install -q --python "$PY" gdown==6.5.2 sqlglot==30.39.0 || fail "can't install gdown/sqlglot"
for f in "$SRC/spider_data.zip" "$SRC/train_ja.json" "$SRC/dev_ja.json" "$SRC/dev.json" \
         results/translate/bird_train.qingqiu.jsonl results/translate/bird_dev.qingqiu.jsonl; do
  [ -f "$f" ] || { step "$PY" scripts/fetch_inputs.py v3-sources --dest "$SRC" || fail "fetch_inputs"; break; }
done

# --- checks before any GPU time is spent
for f in "$SRC/spider_data.zip" "$SRC/train_ja.json" "$SRC/dev_ja.json" "$SRC/dev.json" \
         results/translate/bird_train.qingqiu.jsonl results/translate/bird_dev.qingqiu.jsonl data/sft_gold_v2.jsonl; do
  [ -f "$f" ] || fail "missing $f"
done
fetch_adapter "$(basename "$V2")" "$V2" || fail "v2 adapter: not on disk, not in W&B ($V2)"
"$TRAIN_PY" -c "import torch, transformers, peft, datasets" || fail "no training env at $TRAIN_PY"
"$PY" -c "import sqlglot" 2>/dev/null || ~/.local/bin/uv pip install -q --python "$PY" sqlglot==30.39.0 ||
  fail "can't install sqlglot"
"$PY" -c "import sqlglot; assert sqlglot.__version__.startswith('30.39'), sqlglot.__version__" || fail "sqlglot version"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

# --- 1. databases
if [ "$FROM" -le 2 ]; then
mkdir -p "$DB" "$SRC/multispider"
cp "$SRC/train_ja.json" "$SRC/dev_ja.json" "$SRC/multispider/"
step unzip -q -o "$SRC/spider_data.zip" 'spider_data/database/*' -d "$DB" || fail "Spider unzip"
step ~/vllm/.venv/bin/python - "$DB/bird" <<'PYEOF' || fail "BIRD download"
import sys
from huggingface_hub import snapshot_download
snapshot_download("prem-research/birdbench", repo_type="dataset", local_dir=sys.argv[1], max_workers=16,
                  allow_patterns=["train/train_databases/*/*.sqlite", "validation/dev_databases/*/*.sqlite"])
PYEOF
echo "Spider databases: $(ls "$DB"/spider_data/database/*/*.sqlite | wc -l) | BIRD train: $(ls "$DB"/bird/train/train_databases/*/*.sqlite | wc -l) | BIRD dev: $(ls "$DB"/bird/validation/dev_databases/*/*.sqlite | wc -l) | $(du -sh "$DB" | cut -f1)"

# --- 2. training mix and test sets (W&B Artifacts sft-mix-v3, text2sql-tests-ja)
step "$PY" scripts/build_mix.py --spider-db "$DB/spider_data/database" --multispider "$SRC/multispider" \
  --bird-train-db "$DB/bird/train/train_databases" --bird-dev-db "$DB/bird/validation/dev_databases" \
  --bird-ja results/translate --bird-dev-json "$SRC/dev.json" --log || fail "build_mix"
fi
for s in manufacturing_ja spider_dev_ja bird_dev_ja; do [ -s "data/$s.jsonl" ] || fail "no test set $s"; done

# --- 3. train, batch 4 as v1 and v2. Examples over 3,072 tokens (94, 0.6%) are left out: length grouping puts the
# longest together, and 4 of ~4k tokens need more than the 140 GB without gradient checkpointing. (Micro-batches of
# 2 with accumulation fit but ran at half the speed: the step is CPU-bound, so the cost is per micro-batch.)
step env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$TRAIN_PY" selfhosted/train_sft_local.py --data sft-mix-v3:latest --lora-r 8 --no-grad-ckpt --seed 0 \
  --batch 4 --max-len 3072 --epochs 1 --eval-steps 250 --group-by-length --keep-last || fail "training"
V3=$("$PY" - "$NAME" <<'PYEOF'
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
) || fail "no v3 adapter"
[ -f "$V3/adapter_config.json" ] || fail "v3 adapter folder incomplete: $V3"
echo "adapters: v2 $V2 | v3 $V3"

# --- 4. serve both models on the one GPU (the large one first: each server sizes itself from free memory)
pkill -f "vllm serve"; sleep 20
nohup "$VLLM" serve openai/gpt-oss-120b --port 8001 --gpu-memory-utilization 0.60 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser openai > ~/vllm-large-v3.log 2>&1 < /dev/null &
wait_healthy() { for _ in $(seq 1 90); do curl -sf "localhost:$1/health" >/dev/null && return 0; sleep 10; done; return 1; }
wait_healthy 8001 || { tail -n 30 ~/vllm-large-v3.log; fail "large server"; }
nohup "$VLLM" serve Qwen/Qwen3-4B-Instruct-2507 --port 8002 --gpu-memory-utilization 0.25 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes --enable-lora --max-lora-rank 32 --max-loras 2 \
  --lora-modules "qwen3-4b-sft-v2=$V2" "qwen3-4b-sft-v3=$V3" > ~/vllm-small-v3.log 2>&1 < /dev/null &
wait_healthy 8002 || { tail -n 30 ~/vllm-small-v3.log; fail "student server"; }

# --- 5. evaluations: two chains in parallel; a failed evaluation is logged and the chain goes on
# (wait for the two chains by pid: a bare `wait` also waits for the model servers started above, which never exit)
(
  step "$PY" scripts/run_eval.py --models vllm-qwen3-4b-sft-v3 --glossary --trials 3 --concurrency 16
  for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
    step "$PY" scripts/run_eval.py --models vllm-qwen3-4b-sft-v3,vllm-qwen3-4b --glossary --split "$s" --concurrency 24
  done
  step "$PY" scripts/run_eval.py --models vllm-qwen3-4b-sft-v2 --split manufacturing_ja --concurrency 24
) > ~/v3-student.log 2>&1 &
STUDENT_CHAIN=$!
(
  for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
    step "$PY" scripts/run_eval.py --models vllm-gpt-oss-120b --glossary --split "$s" --concurrency 16
  done
) > ~/v3-large.log 2>&1 &
LARGE_CHAIN=$!
wait "$STUDENT_CHAIN" "$LARGE_CHAIN"
grep -h "exit=" ~/v3-student.log ~/v3-large.log
pkill -f "vllm serve"

# --- 6. logs and results to W&B
"$PY" - <<'PYEOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT, RESULTS, git_rev
logs = RESULTS / "logs"; logs.mkdir(exist_ok=True)
for f in ("v3.log", "v3-student.log", "v3-large.log", "vllm-large-v3.log", "vllm-small-v3.log"):
    if (Path.home() / f).exists():
        shutil.copy(Path.home() / f, logs / f)
run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="results-upload", name="pipeline-results",
                 config={"git": git_rev(), "source": "pipeline_v3 (real-data training mix)"})
art = wandb.Artifact("pipeline-results", type="results", metadata={"files": sorted(p.name for p in RESULTS.iterdir())})
art.add_dir(str(RESULTS)); run.log_artifact(art); run.finish()
PYEOF
echo "V3 OK"
