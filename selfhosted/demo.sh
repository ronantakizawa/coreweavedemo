#!/bin/bash
# The live demo on the self-hosted GPU (no W&B Inference credits needed), from the Mac, in one command each way:
#   selfhosted/demo.sh up     start the VM, copy the repo, start the models on it (selfhosted/demo_up.sh), start the watcher
#                          (it stops the VM when the demo ends or after CAP_H hours, default 4), open the SSH tunnel
#                          the console uses, wait until the backend has answered a test question
#   selfhosted/demo.sh down   stop the models; the watcher then stops the VM through the Nebius API
# Needs the Nebius CLI logged in (the watcher refuses to start if the login ends before its cap) and ssh as demo@<ip>.
# About $5.40 an hour while the VM runs; gpt-oss-120b takes 5-10 minutes to load.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
ID=${VM_ID:-computeinstance-e00nde8vnrs7sawsy8}
NEBIUS=${NEBIUS:-$HOME/.nebius/bin/nebius}
CAP_H=${CAP_H:-4}
SSH_OPTS=(-o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes
          -o StrictHostKeyChecking=accept-new)

vm() {  # prints: <state> <public ip>
  "$NEBIUS" --no-browser --auth-timeout 30s compute instance get --id "$ID" --format json | python3 -c "
import json, sys
s = json.load(sys.stdin)['status']
nics = s.get('network_interfaces') or [{}]
print(s['state'], (nics[0].get('public_ip_address') or {}).get('address', '-').split('/')[0])"
}

case "${1:-}" in
  up)
    "$NEBIUS" --no-browser --auth-timeout 30s compute instance start --id "$ID" > /dev/null || exit 1
    for _ in $(seq 1 40); do read -r state addr < <(vm); [ "$state" = RUNNING ] && [ "$addr" != - ] && break; sleep 15; done
    [ "$state" = RUNNING ] || { echo "VM not running ($state)"; exit 1; }
    H=demo@$addr
    echo "VM running at $addr"
    for _ in $(seq 1 30); do ssh "${SSH_OPTS[@]}" "$H" true 2>/dev/null && break; sleep 10; done
    rsync -az -e "ssh ${SSH_OPTS[*]}" --exclude .venv --exclude 'results*' --exclude runs --exclude wandb \
      --exclude __pycache__ --exclude .env --exclude presets.local.json --exclude artifacts --exclude 'sft_mix_*.jsonl' \
      ./ "$H:~/ja/repo/" || { echo "copying the repo failed"; exit 1; }
    ssh "${SSH_OPTS[@]}" "$H" 'nohup bash ~/ja/repo/selfhosted/demo_up.sh > /dev/null 2>&1 < /dev/null &'
    sleep 5
    mkdir -p results/logs
    nohup selfhosted/watch_vm.sh "$H" "$ID" 'DEMO_DONE' "$CAP_H" '~/demo.log' > results/logs/watch-demo.log 2>&1 &
    sleep 3
    head -n 3 results/logs/watch-demo.log
    nohup ssh "${SSH_OPTS[@]}" -N -L 8001:localhost:8001 -L 8002:localhost:8002 "$H" > /dev/null 2>&1 &
    echo "tunnel open: localhost:8001 gpt-oss-120b, localhost:8002 Qwen3-4B + v2/v3/v3.1 adapters"
    echo "waiting for the backend (gpt-oss-120b takes 5-10 min to load)..."
    for _ in $(seq 1 60); do
      out=$(ssh "${SSH_OPTS[@]}" "$H" 'grep -E "up on|smoke|DEMO READY|DEMO FAILED" ~/demo.log' 2>/dev/null)
      echo "$out" | grep -q -E "DEMO READY|DEMO FAILED" && break
      sleep 20
    done
    echo "$out"
    echo
    echo "Console: CONSOLE_MODEL=vllm-gpt-oss-120b CONSOLE_STUDENT=vllm-qwen3-4b-sft-v3-1 \\"
    echo "         CONSOLE_LARGE=vllm-gpt-oss-120b streamlit run app/console.py"
    echo "Finish:  selfhosted/demo.sh down"
    ;;
  down)
    read -r state addr < <(vm)
    [ "$state" = RUNNING ] && ssh "${SSH_OPTS[@]}" "demo@$addr" 'bash ~/ja/repo/selfhosted/demo_up.sh stop'
    pkill -f "ssh .*-L 8001:localhost:8001" || true
    echo "models stopped; the watcher stops the VM within a few minutes (results/logs/watch-demo.log)"
    ;;
  *)
    echo "usage: selfhosted/demo.sh up|down"
    exit 2
    ;;
esac
