#!/bin/bash
# Mac side of an unattended GPU job: wait until a marker appears in the VM's logs, copy the results back, then stop
# the VM through the Nebius API. A guest OS shutdown does not stop billing on Nebius (the VM is auto-recovered), so
# only the API stop counts.
#
# Lessons built in (tasks/lessons.md, 2026-12-09): every poll prints a heartbeat with what it saw; ssh errors are
# shown, not hidden; the first poll must succeed or the script stops right away (a done-check that can never
# match is caught at start, not hours later); one `tail -n` per log file; a hard time cap stops the VM anyway.
# The stop goes through the Nebius CLI, whose browser login lasts 12 hours: the script refuses to start unless the
# CLI works without a browser and its login outlives the cap (an expired login would leave the VM running).
# Keep the Mac's lid open until the VM is stopped: a closed lid sleeps the Mac (caffeinate's idle-sleep assertion
# doesn't prevent it), which pauses this watcher while the VM keeps billing (2026-12-10: asleep 09:15-09:25).
#
# Usage: selfhosted/watch_vm.sh <user@ip> <instance-id> <marker-regex> <cap-hours> <remote-log> [<remote-log> ...]
#   e.g. selfhosted/watch_vm.sh demo@89.169.125.103 computeinstance-e00nde8vnrs7sawsy8 'S2_DONE' 2 '~/s2.log'
# Run it in a terminal or with plain output redirection: piping it through grep without --line-buffered holds the
# heartbeat lines back for half an hour.
set -u
HOST=$1; ID=$2; MARK=$3; CAP_H=$4; shift 4; LOGS=("$@")
NEBIUS=${NEBIUS:-$HOME/.nebius/bin/nebius}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
deadline=$(( $(date +%s) + CAP_H * 3600 ))

if ! err=$("$NEBIUS" --no-browser --auth-timeout 20s compute instance get --id "$ID" --format json 2>&1 >/dev/null); then
  echo "the Nebius CLI can't read $ID, not watching (log in by running any nebius command, or fix the id):"
  echo "$err" | head -n 2; exit 2
fi
exp=$(grep -o 'expires_at: [0-9]*' "$HOME/.nebius/credentials.yaml" 2>/dev/null | awk '{print $2}' | sort -n | tail -n 1)
if [ -z "$exp" ]; then
  echo "WARNING: can't read when the Nebius login expires; it must last past the ${CAP_H} h cap or the stop fails"
elif [ "$exp" -lt $(( deadline + 600 )) ]; then
  echo "the Nebius login expires at $(date -r "$exp" '+%a %H:%M'), less than 10 min after the ${CAP_H} h cap;"
  echo "lower the cap, or start a fresh 12 h login: rm ~/.nebius/credentials.yaml (it only caches the login), then"
  echo "run any nebius command and finish the login in the browser. Not watching."; exit 2
fi
echo "Nebius login valid until $(date -r "$exp" '+%a %H:%M' 2>/dev/null || echo '?'); cap ends $(date -r "$deadline" '+%a %H:%M')"

# keepalives: a dropped connection fails the poll within ~45 s instead of hanging it (a hung ssh froze an earlier
# watcher for over an hour, past its time cap; 2026-12-09)
SSH_OPTS=(-o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes)
# ... and a hard time limit per command: keepalives start only after login, and a poll that hung in the SSH handshake
# blocked an earlier watcher (2026-12-09). perl's alarm is the portable `timeout` (macOS has none).
limit() { perl -e 'alarm shift; exec @ARGV' "$@"; }
poll() {  # prints the last lines of each log; non-zero if any ssh failed
  local rc=0
  for f in "${LOGS[@]}"; do
    limit 90 ssh "${SSH_OPTS[@]}" "$HOST" "tail -n 5 $f" < /dev/null || rc=1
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
# --update: a newer local file (re-scored or re-analysed on the Mac) is never replaced by the VM's older copy
limit 1800 rsync -az --update -e "ssh ${SSH_OPTS[*]}" "$HOST:~/ja/repo/results/" "$ROOT/results/" < /dev/null && echo "results copied"
for f in "${LOGS[@]}"; do limit 300 scp -q "${SSH_OPTS[@]}" "$HOST:$f" "$ROOT/results/logs/" < /dev/null; done
"$NEBIUS" --no-browser --auth-timeout 120s compute instance stop --id "$ID" 2>&1 | tail -n 2
for _ in 1 2 3 4 5 6; do
  state=$("$NEBIUS" --no-browser --auth-timeout 30s compute instance get --id "$ID" --format json 2>/dev/null |
          python3 -c "import json,sys; print(json.load(sys.stdin)['status']['state'])")
  echo "$(date +%T) instance state: $state"
  if [ "$state" = "STOPPED" ]; then
    # forward the session's Nebius GPU telemetry and the VM logs to W&B; wait 5 min first because the last samples
    # reach the Nebius metrics store with a delay (the VM is stopped, so the wait costs nothing)
    sleep 300
    if "$ROOT/.venv/bin/python" "$ROOT/selfhosted/export_gpu_telemetry.py" > "$ROOT/results/telemetry-export.log" 2>&1
    then echo "GPU telemetry and VM logs forwarded to W&B"
    else echo "WARNING: telemetry export failed (results/telemetry-export.log); run selfhosted/export_gpu_telemetry.py"; fi
    exit 0
  fi
  sleep 20
done
echo "WARNING: the instance is not STOPPED yet; stop it by hand: $NEBIUS compute instance stop --id $ID"
exit 1
