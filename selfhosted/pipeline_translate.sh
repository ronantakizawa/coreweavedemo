#!/bin/bash
# Translation job on the H200 VM: BIRD's questions into Japanese with the best open translation model.
#   1. bake-off on Spider's 1,034 dev questions, which have human Japanese (MultiSpider): Lumen (WMT26 en->ja human
#      score 90.6, tied with Gemini 3.1 Pro), Qingqiu-MT-9B (85.2) and gpt-oss-120b (78.2), each served by vLLM with its
#      own prompt format, scored with COMET (wmt22-comet-da) and chrF against the human Japanese
#   2. BIRD dev (1,534) and train (9,428) questions translated by the winner, with value checks and retries
#   3. W&B: run translation-bakeoff (scores, side-by-side samples), Artifacts translation-bakeoff and bird-ja (lineage
#      from text2sql-sources)
# Needs: results/translate/{spider_dev,bird_dev,bird_train}.jsonl (translate_questions.py prepare, on the Mac), the
# repo in ~/ja/repo with its .env, ~/ja/.venv, ~/vllm/.venv (gpt-oss-120b in the Hugging Face cache), uv.
# Launch from the Mac (repo root); the VM has no GitHub access:
#   rsync -az --exclude .venv --exclude 'results*' --exclude runs --exclude wandb --exclude __pycache__ \
#     --exclude .env --exclude presets.local.json --exclude artifacts ./ demo@<ip>:~/ja/repo/
#   rsync -au results/ demo@<ip>:~/ja/repo/results/
#   ssh demo@<ip> 'nohup bash ~/ja/repo/selfhosted/pipeline_translate.sh > ~/translate.log 2>&1 < /dev/null &'
#   selfhosted/watch_vm.sh demo@<ip> computeinstance-e00nde8vnrs7sawsy8 'TRANSLATE_DONE' 3 '~/translate.log'
# Ends with TRANSLATE_DONE in every case (trap), so the watcher can stop the VM.
set -uo pipefail
trap 'pkill -f "vllm serve"; echo TRANSLATE_DONE' EXIT
cd ~/ja/repo
PY=~/ja/.venv/bin/python; VLLM=~/vllm/.venv/bin/vllm; VPY=~/vllm/.venv/bin/python; UV=~/.local/bin/uv
T=results/translate; M=~/models
# (the exit status is saved first: a $(date) in the same echo would reset $? to 0)
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; echo "===== $(date +%T) exit=$rc $*"; return $rc; }
set -a; . ./.env; set +a
mkdir -p "$M"

for f in spider_dev bird_dev bird_train; do
  [ -s "$T/$f.jsonl" ] || { echo "TRANSLATE FAILED: missing $T/$f.jsonl (prepare on the Mac, then rsync results/)"; exit 1; }
done
free_gb() { df --output=avail -BG "$HOME" | tail -n 1 | tr -dc 0-9; }
echo "disk free: $(free_gb) GB"
[ "$(free_gb)" -ge 55 ] || { echo "TRANSLATE FAILED: need 55 GB free for the two models and COMET"; exit 1; }

step "$VPY" - <<'PYEOF' || { echo "TRANSLATE FAILED: model download"; exit 1; }
import os
from huggingface_hub import snapshot_download
m = os.path.expanduser("~/models")
snapshot_download("ATH-MaaS/Qwen-MT-Lumen", local_dir=f"{m}/lumen", allow_patterns=["model_shards/*"])
snapshot_download("WPS-Qingqiu/Qingqiu-MT-9B", local_dir=f"{m}/qingqiu")
PYEOF
echo "disk free after downloads: $(free_gb) GB"

serve() {  # serve <name>: start the model's vLLM server on :8003 and wait until it answers
  local name=$1 args
  case $name in
    lumen) args=("$M/lumen/model_shards" --max-model-len 4096 --chat-template "$M/lumen/model_shards/chat_template.jinja") ;;
    qingqiu) args=("$M/qingqiu" --max-model-len 4096) ;;
    gpt-oss) args=(openai/gpt-oss-120b --max-model-len 8192) ;;
  esac
  pkill -f "vllm serve"; sleep 15
  nohup "$VLLM" serve "${args[@]}" --served-model-name "$name" --port 8003 --gpu-memory-utilization 0.90 \
    > ~/vllm-"$name".log 2>&1 < /dev/null &
  for _ in $(seq 1 90); do curl -sf localhost:8003/health > /dev/null && { echo "server $name is up"; return 0; }; sleep 10; done
  echo "server $name did not start:"; tail -n 30 ~/vllm-"$name".log; return 1
}
translate() {  # translate <model> <items>
  step "$PY" selfhosted/translate_questions.py translate --model "$1" --served-name "$1" --base-url http://localhost:8003/v1 \
    --input "$T/$2.jsonl" --output "$T/$2.$1.jsonl" --concurrency 128
}

# 1. bake-off on Spider dev; a model whose server doesn't start is skipped, not fatal
for model in lumen qingqiu gpt-oss; do
  if serve "$model"; then translate "$model" spider_dev || echo "($model translation failed; skipped)"; fi
done
pkill -f "vllm serve"; sleep 15
ls "$T"/spider_dev.*.jsonl > /dev/null 2>&1 || { echo "TRANSLATE FAILED: no model translated the bake-off set"; exit 1; }

# scoring in its own env: unbabel-comet pins its own dependencies; torch comes from uv's cache (hardlinked)
if [ ! -x ~/comet/.venv/bin/python ]; then
  "$UV" venv -q -p 3.12 ~/comet/.venv &&
  VIRTUAL_ENV=~/comet/.venv "$UV" pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 &&
  VIRTUAL_ENV=~/comet/.venv "$UV" pip install -q unbabel-comet sacrebleu wandb ||
  { echo "TRANSLATE FAILED: COMET environment"; exit 1; }
fi
step ~/comet/.venv/bin/python scripts/score_translations.py "$T"/spider_dev.*.jsonl ||
  { echo "TRANSLATE FAILED: scoring"; exit 1; }
WIN=$("$PY" -c "import json; print(json.load(open('$T/bakeoff.json'))['winner'])")
echo "bake-off winner: $WIN"

# 2. BIRD with the winner
serve "$WIN" || { echo "TRANSLATE FAILED: the winner's server did not start"; exit 1; }
translate "$WIN" bird_dev || { echo "TRANSLATE FAILED: BIRD dev"; exit 1; }
translate "$WIN" bird_train || { echo "TRANSLATE FAILED: BIRD train"; exit 1; }
pkill -f "vllm serve"

# 3. W&B
step "$PY" selfhosted/translate_questions.py upload || { echo "TRANSLATE FAILED: upload"; exit 1; }
cp ~/translate.log ~/vllm-*.log "$T"/ 2> /dev/null
echo "TRANSLATE OK"
