#!/bin/bash
# After pipeline_v3.sh (on the Mac, no GPU): paired tests, cascades and business numbers for every test set, each
# logged to W&B. Reads the results the watcher copied back into results/.
#   factory (117 x 3 runs): v3 + glossary against v2, the base student and gpt-oss-120b (all + glossary except v2,
#                           whose best setting is without it); cascade v3 -> gpt-oss for each run
#   manufacturing_ja, spider_dev_ja, bird_dev_ja: v3 against the base student and gpt-oss-120b (and v2 on
#                           manufacturing); cascade v3 -> gpt-oss
# Usage: selfhosted/analyze_v3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
R=results
step() { echo; echo "===== $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || echo "===== exit=$rc $*"; return $rc; }
f() { echo "$R/$1_t${2:-0}.jsonl"; }  # f <config> [trial]

V3=vllm-qwen3-4b-sft-v3-glossary-n3
BASE=vllm-qwen3-4b-glossary-n3
BIG=vllm-gpt-oss-120b-glossary-n3
V2=vllm-qwen3-4b-sft-v2-n3

missing=0
for x in "$(f $V3)" "$(f $V3 1)" "$(f $V3 2)" "$(f $BASE)" "$(f $BIG)" "$(f $V2)"; do
  [ -f "$x" ] || { echo "missing $x"; missing=1; }
done
for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
  for c in $V3 $BASE $BIG; do [ -f "$(f $c-$s)" ] || { echo "missing $(f $c-$s)"; missing=1; }; done
done
[ $missing -eq 0 ] || echo "(some results are missing; their comparisons are skipped)"

run_if() { for x in "$@"; do case "$x" in *.jsonl) [ -f "$x" ] || return 0;; esac; done; step "$@"; }

# factory: the fiscal-calendar test (paired by question, run 0)
run_if $PY scripts/compare.py "$(f $V2)" "$(f $V3)" --log
run_if $PY scripts/compare.py "$(f $BASE)" "$(f $V3)" --log
run_if $PY scripts/compare.py "$(f $BIG)" "$(f $V3)" --log
for t in 0 1 2; do
  run_if $PY scripts/cascade_report.py --student "$(f $V3 $t)" --large "$(f $BIG $t)" \
    --out "$R/cascade_v3_t$t.json" --name "cascade-v3-t$t" --log
done

# the three tests on unseen databases
for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
  run_if $PY scripts/compare.py "$(f $BASE-$s)" "$(f $V3-$s)" --log
  run_if $PY scripts/compare.py "$(f $BIG-$s)" "$(f $V3-$s)" --log
  run_if $PY scripts/cascade_report.py --student "$(f $V3-$s)" --large "$(f $BIG-$s)" \
    --out "$R/cascade_v3_$s.json" --name "cascade-v3-$s" --log
done
run_if $PY scripts/compare.py "$(f $V2-manufacturing_ja)" "$(f $V3-manufacturing_ja)" --log

# business numbers for every v3-era result (each test set on its own: the files are grouped by name)
for s in "" -manufacturing_ja -spider_dev_ja -bird_dev_ja; do
  files=$(ls $R/*-n3"$s"_t0.jsonl 2>/dev/null | grep -E "(sft-v3|qwen3-4b-glossary|gpt-oss-120b-glossary|sft-v2-n3)" )
  [ -n "$files" ] && step $PY scripts/business_report.py $files
done

# lenient scoring: an answer whose result contains the gold result also counts (extra columns allowed), because
# strict execution accuracy rewards the benchmark's answer format, which the fine-tune learned. Needs the test
# databases copied from the VM: V3DB=<copy of ~/v3db> selfhosted/analyze_v3.sh
if [ -n "${V3DB:-}" ]; then
  L=$R/lenient
  step $PY scripts/rescore_lenient.py $R/vllm-*-n3-manufacturing_ja_t0.jsonl $R/vllm-*-n3-spider_dev_ja_t0.jsonl \
    $R/vllm-*-n3-bird_dev_ja_t0.jsonl $R/$BASE"_t"*.jsonl $R/$V2"_t"*.jsonl $R/$V3"_t"*.jsonl $R/$BIG"_t"*.jsonl \
    --db-root "$V3DB" --log
  for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
    run_if $PY scripts/compare.py "$L/$BASE-${s}_t0.jsonl" "$L/$V3-${s}_t0.jsonl" --log --tag lenient
    run_if $PY scripts/compare.py "$L/$BIG-${s}_t0.jsonl" "$L/$V3-${s}_t0.jsonl" --log --tag lenient
    run_if $PY scripts/cascade_report.py --student "$L/$V3-${s}_t0.jsonl" --large "$L/$BIG-${s}_t0.jsonl" \
      --out "$L/cascade_v3_$s.json" --name "cascade-v3-$s-lenient" --log
  done
  run_if $PY scripts/compare.py "$L/$V2-manufacturing_ja_t0.jsonl" "$L/$V3-manufacturing_ja_t0.jsonl" --log --tag lenient
fi

# safety gates (gate_report.py): one model agreeing with itself vs the two models agreeing, replayed from the same
# evaluations; the rule is chosen on BIRD dev and applied unchanged to the other sets. Lenient scoring for the
# Spider/BIRD sets (the factory scores are the same either way).
if [ -n "${V3DB:-}" ]; then
  pairs=()
  for t in 0 1 2; do pairs+=(--pair "factory_eval:t$t" "$(f $V3 $t)" "$(f $BIG $t)"); done
  for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
    pairs+=(--pair "$s" "$L/$V3-${s}_t0.jsonl" "$L/$BIG-${s}_t0.jsonl")
  done
  step $PY scripts/gate_report.py "${pairs[@]}" --db-root "$V3DB" --choose-on bird_dev_ja --name gate-report --log
fi
