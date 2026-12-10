#!/bin/bash
# The report's evaluations for Qwen3.8-27B and its Serverless-SFT LoRA, on our H200 with vLLM (selfhosted/serve_qwen38.sh);
# gpt-oss-120b's results from Dec 8-9 (same GPU, harness and questions) are reused. Ordered by importance, in case a
# time cap stops it early: the factory test (3 runs each), the probe (fine-tuned, 3 runs), then the unseen databases
# from smallest to largest (1 run each), then the lenient rescoring. Writes ~/qwen38-eval.log; ends with
# QWEN38_DONE <time> ok|FAILED: <step>, and stops the vLLM server either way.
# Run on the GPU VM: nohup bash selfhosted/eval_qwen38_vm.sh > /dev/null 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
exec >> ~/qwen38-eval.log 2>&1
echo "===== $(date +%T) Qwen3.8-27B evaluation starting"
PY=$HOME/ja/.venv/bin/python
FT=vllm-sft-qwen38-27b BASE=vllm-qwen3.8-27b
finish() { bash selfhosted/serve_qwen38.sh stop > /dev/null 2>&1; echo "QWEN38_DONE $(date +%T) $1"; exit 0; }
bash selfhosted/serve_qwen38.sh; tail -n 1 ~/qwen38-serve.log | grep -q SERVE_READY || finish "FAILED: serve"
ev() { "$PY" scripts/run_eval.py "$@" || { sleep 30; "$PY" scripts/run_eval.py "$@"; }; }
ev --models $FT,$BASE --glossary --trials 3 --concurrency 32 || finish "FAILED: factory"
# the base model with thinking on, one run: if it doesn't beat the fine-tuned model, a thinking-trained LoRA isn't worth it
ev --models vllm-qwen3.8-27b-think --glossary --concurrency 32 || finish "FAILED: thinking"
ev --models $FT --glossary --split factory_probe --trials 3 --concurrency 32 || finish "FAILED: probe"
for s in bird_dev_ja_flagged manufacturing_ja spider_dev_ja bird_dev_ja; do
  ev --models $FT,$BASE --glossary --split $s --concurrency 32 || finish "FAILED: $s"
done
"$PY" scripts/rescore_lenient.py \
  results/{$FT,$BASE}-glossary-n3-{manufacturing_ja,spider_dev_ja,bird_dev_ja,bird_dev_ja_flagged}_t0.jsonl \
  --db-root ~/v3db || finish "FAILED: lenient"
finish ok
