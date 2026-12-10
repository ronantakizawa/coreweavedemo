#!/bin/bash
# After pipeline_v31.sh (on the Mac, no GPU): did the measure-vs-phrasing fix work, and what does it unlock?
#   1. factory (3 runs): v3.1 vs v3 paired; can v3.1 answer alone within the limit (business_report), and the
#      student-first cascade v3.1 -> gpt-oss-120b (each run), against v2's cascade (98.0%)
#   2. the measure probe (new phrasings on the factory database, 3 runs): v3.1 vs v3 paired
#   3. no regression on the real databases: lenient re-scoring, v3.1 vs v3 paired
#   4. the agreement gates with v3.1 as the student (gate_report.py)
# Usage: V3DB=<copy of the VM's ~/v3db> selfhosted/analyze_v31.sh   (everything is logged to W&B)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
R=results
L=$R/lenient
step() { echo; echo "===== $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || echo "===== exit=$rc $*"; return $rc; }
f() { echo "$R/$1_t${2:-0}.jsonl"; }
V3=vllm-qwen3-4b-sft-v3-glossary-n3
V31=vllm-qwen3-4b-sft-v3-1-glossary-n3
BIG=vllm-gpt-oss-120b-glossary-n3
: "${V3DB:?set V3DB to the local copy of the test databases}"

# 1. factory
for t in 0 1 2; do
  step $PY scripts/compare.py "$(f $V3 $t)" "$(f $V31 $t)" $([ $t -eq 0 ] && echo --log)
  step $PY scripts/cascade_report.py --student "$(f $V31 $t)" --large "$(f $BIG $t)" \
    --out "$R/cascade_v31_t$t.json" --name "cascade-v31-t$t" --log
done
step $PY scripts/business_report.py $(f $V31 0) $(f $V31 1) $(f $V31 2) $(f $V3 0) $(f $V3 1) $(f $V3 2)

# 2. the probe
for t in 0 1 2; do
  step $PY scripts/compare.py "$(f $V3-factory_probe $t)" "$(f $V31-factory_probe $t)" $([ $t -eq 0 ] && echo --log)
done

# 3. real databases, lenient
step $PY scripts/rescore_lenient.py $R/$V31-manufacturing_ja_t0.jsonl $R/$V31-spider_dev_ja_t0.jsonl \
  $R/$V31-bird_dev_ja_t0.jsonl $R/$V31"_t"*.jsonl $R/$V31-factory_probe_t*.jsonl $R/$V3-factory_probe_t*.jsonl \
  --db-root "$V3DB" --log
for s in manufacturing_ja spider_dev_ja bird_dev_ja; do
  step $PY scripts/compare.py "$L/$V3-${s}_t0.jsonl" "$L/$V31-${s}_t0.jsonl" --log --tag lenient
done

# 4. gates with v3.1 as the student
pairs=()
for t in 0 1 2; do pairs+=(--pair "factory_eval:t$t" "$(f $V31 $t)" "$(f $BIG $t)"); done
for s in manufacturing_ja spider_dev_ja bird_dev_ja; do pairs+=(--pair "$s" "$L/$V31-${s}_t0.jsonl" "$L/$BIG-${s}_t0.jsonl"); done
step $PY scripts/gate_report.py "${pairs[@]}" --db-root "$V3DB" --choose-on bird_dev_ja --name gate-report-v31 --log
