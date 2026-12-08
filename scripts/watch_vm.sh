#!/bin/bash
# Mac side of an unattended GPU job: wait until a marker appears in the VM's logs, copy the results back, then stop
# the VM through the Nebius API. A guest OS shutdown does not stop billing on Nebius (the VM is auto-recovered), so
# only the API stop counts.
#
# Lessons built in (tasks/lessons.md, 2026-12-09): every poll prints a heartbeat with what it saw; ssh errors are
# shown, not hidden; the first poll must succeed or the script stops right away (a done-check that can never
# match is caught at start, not hours later); one `tail -n` per log file; a hard time cap stops the VM anyway.
#
# Usage: scripts/watch_vm.sh <user@ip> <instance-id> <marker-regex> <cap-hours> <remote-log> [<remote-log> ...]
#   e.g. scripts/watch_vm.sh demo@89.169.125.103 computeinstance-e00nde8vnrs7sawsy8 'S2_DONE' 2 '~/s2.log'
set -u
HOST=$1; ID=$2; MARK=$3; CAP_H=$4; shift 4; LOGS=("$@")
NEBIUS=${NEBIUS:-$HOME/.nebius/bin/nebius}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
deadline=$(( $(date +%s) + CAP_H * 3600 ))

poll() {  # prints the last lines of each log; non-zero if any ssh failed
  local rc=0
  for f in "${LOGS[@]}"; do
    ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "tail -n 5 $f" < /dev/null || rc=1
  done
  return $rc
}

out=$(poll 2>&1) || { echo "first poll failed, not watching (fix this before leaving the job alone):"; echo "$out"; exit 2; }
while :; do
  out=$(poll 2>&1); rc=$?
  echo "$(date +%T) rc=$rc last: $(echo "$out" | tail -n 1 | cut -c1-140)"
  if echo "$out" | grep -q -E "$MARK"; then echo "marker seen: $MARK"; break; fi
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "time cap of ${CAP_H} h reached"; break; fi
  sleep 60
done

mkdir -p "$ROOT/results/logs"
rsync -az -e "ssh -o BatchMode=yes" "$HOST:~/ja/repo/results/" "$ROOT/results/" < /dev/null && echo "results copied"
for f in "${LOGS[@]}"; do scp -q -o BatchMode=yes "$HOST:$f" "$ROOT/results/logs/" < /dev/null; done
"$NEBIUS" --no-browser --auth-timeout 120s compute instance stop --id "$ID" 2>&1 | tail -n 2
for _ in 1 2 3 4 5 6; do
  state=$("$NEBIUS" --no-browser compute instance get --id "$ID" --format json 2>/dev/null |
          python3 -c "import json,sys; print(json.load(sys.stdin)['status']['state'])")
  echo "$(date +%T) instance state: $state"
  [ "$state" = "STOPPED" ] && exit 0
  sleep 20
done
echo "WARNING: the instance is not STOPPED yet; stop it by hand: $NEBIUS compute instance stop --id $ID"
exit 1
