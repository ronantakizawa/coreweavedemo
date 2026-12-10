#!/bin/bash
# Serve Qwen3.8-27B and its Serverless-SFT LoRA (ja-sql-qwen38-27b:step1) from one vLLM server on port 8002, for
# evaluations on our own GPU: presets vllm-qwen3.8-27b and vllm-sft-qwen38-27b (src/ja_sql/models.py). The LoRA is
# served under its W&B artifact URI, the name Serverless Inference uses. Thinking is off (the training conversations
# have none), the vision encoder isn't loaded, and tool calls use Qwen3.8's XML format (qwen3_coder parser).
# Run on the GPU VM: bash selfhosted/serve_qwen38.sh [stop]. Prints SERVE_READY or SERVE_FAILED to ~/qwen38-serve.log.
set -uo pipefail
cd "$(dirname "$0")/.."
VLLM=$HOME/vllm/.venv/bin/vllm
PY=$HOME/ja/.venv/bin/python
LORA=$HOME/models/ja-sql-qwen38-27b-step1
NAME="wandb-artifact:///ronantakizawa-demo/ja-text2sql/ja-sql-qwen38-27b:step1"
if [ "${1:-}" = stop ]; then pkill -f "[v]llm serve Qwen/Qwen3.8-27B"; exit 0; fi
exec >> ~/qwen38-serve.log 2>&1
echo "===== $(date +%T) serve_qwen38 starting"
if curl -sf localhost:8002/health > /dev/null; then echo "$(date +%T) SERVE_READY (already up)"; exit 0; fi
# the weights (55.6 GB, public) into the Hugging Face cache, where vllm serve finds them
"$HOME/vllm/.venv/bin/python" -c "from huggingface_hub import snapshot_download; \
snapshot_download('Qwen/Qwen3.8-27B', max_workers=16, allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt'])" \
  || { echo "SERVE_FAILED download"; exit 1; }
echo "$(date +%T) weights in place"
[ -f "$LORA/adapter_config.json" ] || "$PY" - "$LORA" <<'PYEOF' || { echo "SERVE_FAILED lora"; exit 1; }
import sys
sys.path[:0] = ["scripts", "src"]
import _common  # noqa: F401 - loads .env (the W&B key)
import wandb
wandb.Api(timeout=120).artifact("ronantakizawa-demo/ja-text2sql/ja-sql-qwen38-27b:step1", type="lora").download(root=sys.argv[1])
PYEOF
echo "$(date +%T) LoRA in place"
pkill -f "[v]llm serve"; sleep 5
nohup "$VLLM" serve Qwen/Qwen3.8-27B --port 8002 --gpu-memory-utilization 0.90 --max-model-len 32768 \
  --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-lora --max-lora-rank 8 --max-loras 1 \
  --lora-modules "{\"name\": \"$NAME\", \"path\": \"$LORA\", \"base_model_name\": \"Qwen/Qwen3.8-27B\"}" \
  > ~/vllm-qwen38.log 2>&1 < /dev/null &
for _ in $(seq 1 90); do
  curl -sf localhost:8002/health > /dev/null && { echo "$(date +%T) SERVE_READY"; exit 0; }
  sleep 10
done
echo "SERVE_FAILED: vLLM didn't come up"; tail -n 30 ~/vllm-qwen38.log
exit 1
