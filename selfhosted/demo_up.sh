#!/bin/bash
# The live-demo backend on the GPU VM: gpt-oss-120b on :8001, Qwen3-4B with the v2, v3 and v3.1 adapters on :8002 (the
# console's vllm-* presets, reached from the Mac through the SSH tunnel selfhosted/demo.sh opens). Progress goes to
# ~/demo.log, which the Mac watcher polls: "DEMO READY" once both servers have answered a test question through the
# agreement gate, "DEMO FAILED: ..." if not.
#   bash selfhosted/demo_up.sh        start (selfhosted/demo.sh up runs it on the VM)
#   bash selfhosted/demo_up.sh stop   stop the servers and write DEMO_DONE, so the watcher stops the VM
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=~/demo.log
if [ "${1:-}" = stop ]; then
  pkill -f "[v]llm serve"
  echo "DEMO_DONE $(date +%T)" >> "$LOG"
  exit 0
fi
exec >> "$LOG" 2>&1
echo "===== $(date +%T) demo backend starting"
PY=${PY:-$([ -x .venv/bin/python ] && echo "$PWD/.venv/bin/python" || echo "$HOME/ja/.venv/bin/python")}
VLLM=${VLLM:-$HOME/vllm/.venv/bin/vllm}
fail() { echo "DEMO FAILED: $*"; exit 1; }
fetch_adapter() {  # <run name> <folder>: the adapter's W&B model Artifact, when this machine doesn't have it
  [ -f "$2/adapter_config.json" ] && return 0
  "$PY" - "$1" "$2" <<'PYEOF'
import sys
sys.path.insert(0, "scripts")
import wandb
from _common import ENTITY, PROJECT
wandb.Api(timeout=120).artifact(f"{ENTITY}/{PROJECT}/adapter-{sys.argv[1]}:latest").download(root=sys.argv[2])
PYEOF
}
wait_healthy() { for _ in $(seq 1 90); do curl -sf "localhost:$1/health" >/dev/null && return 0; sleep 10; done; return 1; }

[ -f data/factory.db ] || "$PY" scripts/make_data.py > /dev/null || fail "factory database"
mods=()
for v in v2 v3 v3-1; do
  run="local-Qwen3-4B-Instruct-2507-r8-nockpt-$([ $v = v2 ] && echo v2 || echo "mix-${v/-/.}")-s0"
  fetch_adapter "$run" "$HOME/adapters/$run" || fail "adapter $run"
  mods+=("qwen3-4b-sft-$v=$HOME/adapters/$run")
done
pkill -f "[v]llm serve"; sleep 5
nohup "$VLLM" serve openai/gpt-oss-120b --port 8001 --gpu-memory-utilization 0.60 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser openai > ~/vllm-large-demo.log 2>&1 < /dev/null &
wait_healthy 8001 || { tail -n 20 ~/vllm-large-demo.log; fail "gpt-oss-120b server"; }
echo "$(date +%T) gpt-oss-120b up on :8001"
nohup "$VLLM" serve Qwen/Qwen3-4B-Instruct-2507 --port 8002 --gpu-memory-utilization 0.25 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes --enable-lora --max-lora-rank 32 --max-loras 3 \
  --lora-modules "${mods[@]}" > ~/vllm-small-demo.log 2>&1 < /dev/null &
wait_healthy 8002 || { tail -n 20 ~/vllm-small-demo.log; fail "Qwen3-4B server"; }
echo "$(date +%T) Qwen3-4B + adapters (${mods[*]%%=*}) up on :8002"

# smoke test: one factory question through the agreement gate (both models, tool calls, guardrail)
"$PY" - <<'PYEOF' || fail "smoke question"
import asyncio, sys
sys.path.insert(0, "src")
from ja_sql import agent as A
from ja_sql.models import presets
ps = presets()
arg = lambda k: {f: ps[k][f] for f in ("model_name", "base_url", "api_key_env")}  # noqa: E731
r = asyncio.run(A.answer_agreement(arg("vllm-qwen3-4b-sft-v3-1"), arg("vllm-gpt-oss-120b"),
                                   "2025年度の不良数の合計はいくつですか？", "factory", glossary=True, n=3))
print(f"smoke: tier {r['tier']}, agreed {r['agreed']}, sql {r.get('sql')}")
PYEOF
echo "===== $(date +%T) DEMO READY"
