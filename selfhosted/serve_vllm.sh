#!/bin/bash
# Serve the large model and the 4B student (plus its LoRA adapter) with vLLM on one GPU (e.g. 1x H200, 141 GB).
# The agent reaches them through the vllm-* presets in src/ja_sql/models.py (OpenAI-compatible API).
#
#   port 8001  openai/gpt-oss-120b                      (~65 GB weights; tool calls via the openai parser)
#   port 8002  Qwen/Qwen3-4B-Instruct-2507 + adapter    (~8 GB; tool calls via the hermes parser; LoRA "qwen3-4b-sft")
#
# Usage: ADAPTER_DIR=/path/to/lora VLLM=/path/to/vllm selfhosted/serve_vllm.sh   (logs: ~/vllm-large.log, ~/vllm-small.log)
# Start the large server first and wait for it, so the second one sees the memory that is actually left.
# Health checks poll with a generous timeout: loading weights takes minutes (PITFALLS #29).
set -euo pipefail
VLLM=${VLLM:-vllm}
: "${ADAPTER_DIR:?set ADAPTER_DIR to the LoRA adapter folder}"

wait_healthy() {  # port, label
  for _ in $(seq 1 120); do curl -sf "localhost:$1/health" >/dev/null && { echo "$2 up"; return 0; }; sleep 10; done
  echo "$2 did not become healthy in 20 min" >&2; return 1
}

# Make sure both models are fully downloaded first (resumes a partial download; retries on throttling).
for model in openai/gpt-oss-120b Qwen/Qwen3-4B-Instruct-2507; do
  for attempt in 1 2 3; do
    "$(dirname "$VLLM")/python" -c "from huggingface_hub import snapshot_download as s; s('$model')" && break
    echo "download of $model failed (attempt $attempt), retrying in 60 s" >&2; sleep 60
  done
done

nohup "$VLLM" serve openai/gpt-oss-120b --port 8001 --gpu-memory-utilization 0.60 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser openai > ~/vllm-large.log 2>&1 &
wait_healthy 8001 "large (gpt-oss-120b)"

nohup "$VLLM" serve Qwen/Qwen3-4B-Instruct-2507 --port 8002 --gpu-memory-utilization 0.25 --max-model-len 16384 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-lora --max-lora-rank 32 --lora-modules "qwen3-4b-sft=$ADAPTER_DIR" > ~/vllm-small.log 2>&1 &
wait_healthy 8002 "student (Qwen3-4B + LoRA)"
