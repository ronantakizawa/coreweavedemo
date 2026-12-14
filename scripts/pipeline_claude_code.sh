#!/bin/bash
# The closed-model comparison: Claude Haiku 5.5 through the same harness as the open models. Every sample is one
# headless Claude Code session (src/ja_sql/claude_code_agent.py) with our system prompt, glossary and three tools.
# The sessions sign in with your Claude Code login, never an API key: they use your plan's usage, not a per-token
# bill. Each session reports the plan's usage to $TMPDIR/ja-sql-claude-code/plan_usage.json (the share used of the
# 5-hour and 7-day windows), so a long run can be watched and stopped in time.
#
# What it runs (3 samples a question, glossary on, guardrail mismatch: the open models' flags):
#   factory_eval (117 questions), 3 runs, and 1 run without the glossary (as gpt-oss-120b's: what the glossary adds);
#   then the lenient rescoring of the factory runs of Haiku and of the open configurations it is compared with, and the
#   paired tests, strict and lenient.
#   With the argument `unseen`, also manufacturing_ja, spider_dev_ja, bird_dev_ja_flagged and bird_dev_ja, 1 run each,
#   rescored and compared the same way (needs V3DB, the test databases from `make test-dbs`).
#
# Usage: bash scripts/pipeline_claude_code.sh [unseen]
#   Needs the claude CLI on PATH, signed in (run `claude` once), and .env with the W&B lines. CONC: concurrent
#   questions (6, so 18 sessions at once).
# Resumable: every evaluation skips a trial whose results file already has every question (run_eval.py --skip-done).

# -u: an unset variable is an error; pipefail: a pipeline fails when any command in it fails
set -uo pipefail
# run from the repo root, wherever the script is called from
cd "$(dirname "$0")/.."
PY=.venv/bin/python
M=claude-haiku-5-5 BIG=gpt-oss-120b FT=sft-qwen38-27b G=-glossary-n3
CONC=${CONC:-6}
export V3DB=${V3DB:-$HOME/v3db}
R=results L=results/lenient
# step CMD...: print a timestamped header, run CMD, log a nonzero exit code and return it
step() { echo; echo "===== $(date +%T) $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || echo "===== exit=$rc $*"; return $rc; }

# 0. the login: one session, no tools. apiKeySource must be "none" (the Claude Code login, not an API key).
step bash -c "echo 'Reply with OK.' | env -u ANTHROPIC_API_KEY claude -p --model $M --tools '' --strict-mcp-config \
  --setting-sources '' --no-session-persistence --output-format stream-json --verbose \
  | grep -o '\"apiKeySource\":\"[a-zA-Z_]*\"\|\"result\":\"[^\"]*\"'" || exit 1

# 1. the factory test, 3 runs; then 1 run without the glossary, as pipeline_coreweave.sh runs gpt-oss-120b
step $PY scripts/run_eval.py --skip-done --models $M --glossary --trials 3 --concurrency $CONC || exit 1
step $PY scripts/run_eval.py --skip-done --models $M --concurrency $CONC || exit 1

# 2. lenient rescoring of the factory runs: Haiku adds columns (row counts, date ranges, IDs) that the strict scorer
# counts wrong, so the comparison shows both rules, for the open models too
files=()
for m in $M $BIG $FT; do for t in 0 1 2; do files+=("$R/$m${G}_t$t.jsonl"); done; done
files+=("$R/$M-n3_t0.jsonl" "$R/$BIG-n3_t0.jsonl")  # without the glossary: Haiku's and gpt-oss-120b's
step $PY scripts/rescore_lenient.py "${files[@]}" --db-root "$V3DB" --log

# 3. paired tests against each open configuration (A) with Haiku as B, per factory run, strict and lenient (logged
# to W&B for run 0 only, as pipeline_coreweave.sh does)
for o in $BIG $FT; do
  for t in 0 1 2; do
    log=$([ $t -eq 0 ] && echo --log)
    step $PY scripts/compare.py "$R/$o${G}_t$t.jsonl" "$R/$M${G}_t$t.jsonl" $log
    step $PY scripts/compare.py "$L/$o${G}_t$t.jsonl" "$L/$M${G}_t$t.jsonl" $log --tag lenient
  done
done

# 4. the unseen databases (optional)
if [ "${1:-}" = unseen ]; then
  for s in manufacturing_ja spider_dev_ja bird_dev_ja_flagged bird_dev_ja; do
    step $PY scripts/run_eval.py --skip-done --models $M --glossary --split $s --concurrency $CONC
  done
  step $PY scripts/rescore_lenient.py $R/$M$G-{manufacturing_ja,spider_dev_ja,bird_dev_ja,bird_dev_ja_flagged}_t0.jsonl \
    --db-root "$V3DB" --log
  for o in $BIG $FT; do
    for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
      step $PY scripts/compare.py "$L/$o$G-${s}_t0.jsonl" "$L/$M$G-${s}_t0.jsonl" --log --tag lenient
    done
  done
fi

# 5. results/ as a new version of the Artifact pipeline-results, and the deploy-decision view (it lists every
# built-in preset's factory runs, Haiku's included)
step $PY scripts/log_results.py --note "Claude Haiku 5.5 through Claude Code (scripts/pipeline_claude_code.sh)"
step $PY scripts/setup_workspaces.py
# the end marker, for anyone watching the log
echo "CLAUDE_CODE_DONE $(date +%T)"
