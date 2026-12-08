"""Why a model's SQL fails: its tool errors, read from its Weave evaluation trace, plus what its training data taught.

For each evaluation (by the name run_eval.py logged, e.g. vllm-qwen3-4b-sft-n3-t0) it finds the evaluation's trace
in Weave and reads every execute_tool call in it. Each run_sql error is classified by reading the query against the
evaluation database's schema:

  undefined_alias         the query uses t.col but no table in it is called t
  column_on_wrong_table   t is a table of the query, but col belongs to another table
  unknown_column          col is not a column of any table
  other                   anything else (syntax, functions, ...)

From the evaluation's results file it adds how the failed answers ended (tool errors and steps per sample: an agent
that stops after one error, with steps left, didn't try to fix its query).

Training-data check, per file: examples, examples with a failed query, examples where a failed query is followed by
a working one (a recovery the model could learn from), and the table aliases in the SQL with the table each one
stands for (consistent: every alias always names the same table, so a model can learn letters instead of the schema).

Writes results/tool_errors.json for build_report.py.

Usage:
  python scripts/tool_errors.py vllm-qwen3-4b-sft-n3-t0 vllm-qwen3-4b-sft-r8-n3-t0
  python scripts/tool_errors.py vllm-qwen3-4b-sft-n3-t0 --train data/sft_gold.jsonl data/sft_distill_vllm-gpt-oss-120b.jsonl
"""
import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from pathlib import Path

from _common import DATA, RESULTS, WEAVE_PROJECT, read_jsonl

STOP = {"on", "where", "join", "left", "right", "inner", "outer", "cross", "natural", "group", "order", "limit",
        "using", "union", "having"}
TABLE_REF = re.compile(r'\b(?:FROM|JOIN)\s+("(?:[^"]|"")+"|\w+)(?:\s+(?:AS\s+)?([A-Za-z_]\w*))?', re.I)
NO_COLUMN = re.compile(r"no such column: (?:([^\s.]+)\.)?(\S+)")


def schema(db: Path) -> dict[str, set[str]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: {r[1] for r in con.execute(f'PRAGMA table_info("{t}")')} for t in tables}
    finally:
        con.close()


def aliases(sql: str) -> dict[str, str]:
    """alias -> table for the tables in a query's FROM/JOIN clauses (a table without an alias maps to itself)."""
    out = {}
    for table, alias in TABLE_REF.findall(sql):
        table = table.strip('"').replace('""', '"')
        out[table] = table
        if alias and alias.lower() not in STOP:
            out[alias] = table
    return out


def classify(sql: str, error: str, tables: dict[str, set[str]]) -> str:
    m = NO_COLUMN.search(error)
    if not m:
        return "other"
    alias, col = m.group(1), m.group(2).strip('"')
    known = any(col in cols for cols in tables.values())
    if alias is None:
        return "other" if known else "unknown_column"  # unqualified and known: ambiguous or a typo elsewhere
    alias = alias.strip('"')
    refs = aliases(sql)
    if alias not in refs:
        return "undefined_alias"
    return "column_on_wrong_table" if known and col not in tables.get(refs[alias], set()) else (
        "unknown_column" if not known else "other")


def eval_errors(client, name: str, tables: dict[str, set[str]]) -> dict:
    ent, proj = WEAVE_PROJECT.split("/")
    evals = [c for c in client.get_calls(filter={"op_names": [f"weave:///{ent}/{proj}/op/Evaluation.evaluate:*"]},
                                         columns=["display_name", "trace_id", "started_at"])
             if c.display_name == name]
    if not evals:
        return {"error": f"no Weave evaluation named {name}"}
    ev = max(evals, key=lambda c: c.started_at)  # the latest evaluation with this name
    calls = list(client.get_calls(filter={"op_names": [f"weave:///{ent}/{proj}/op/execute_tool:*"],
                                          "trace_ids": [ev.trace_id]}, columns=["inputs", "output"]))
    sql_calls = [c for c in calls if c.inputs.get("name") == "run_sql"]
    errors = []
    for c in sql_calls:
        text, info = (c.output or ["", {}])[0], (c.output or ["", {}])[1]
        if isinstance(info, dict) and info.get("error"):
            errors.append((info.get("sql") or json.loads(c.inputs.get("args_json") or "{}").get("sql", ""), str(text)))
    kinds = Counter(classify(sql, err, tables) for sql, err in errors)
    messages = Counter(err.removeprefix("ERROR: ")[:120] for _, err in errors)
    return {"trace_id": ev.trace_id, "tool_calls": len(calls), "run_sql": len(sql_calls), "run_sql_errors": len(errors),
            "by_kind": dict(kinds.most_common()), "top_errors": messages.most_common(5),
            "example": {"sql": errors[0][0], "error": errors[0][1]} if errors else None}


def how_failures_ended(name: str, samples: int = 3) -> dict | None:
    """From the results file: tool errors and steps per sample among answers that ended without working SQL."""
    path = RESULTS / (re.sub(r"-t(\d+)$", r"_t\1", name) + ".jsonl")
    if not path.exists():
        return None
    recs = read_jsonl(path)
    failed = [r for r in recs if not r.get("sql")]
    if not failed:
        return {"answers": len(recs), "without_sql": 0}
    return {"answers": len(recs), "without_sql": len(failed),
            "failure_types": dict(Counter(r["failure_type"] for r in failed)),
            "tool_errors_per_sample": sum(r["tool_errors"] for r in failed) / (samples * len(failed)),
            "steps_per_sample": sum(r["steps"] for r in failed) / (samples * len(failed)),
            "truncated": sum(bool(r["truncated"]) for r in failed)}


def sql_of(call: dict) -> str | None:
    if call["function"]["name"] != "run_sql":
        return None
    args = call["function"]["arguments"]
    return (json.loads(args) if isinstance(args, str) else args).get("sql", "")


def training_check(path: Path) -> dict:
    rows = read_jsonl(path)
    with_error = with_recovery = 0
    pairs = Counter()
    for r in rows:
        results = {m.get("tool_call_id"): str(m.get("content", "")) for m in r["messages"] if m.get("role") == "tool"}
        outcomes = []  # True = a run_sql that worked, False = one that failed, in order
        for m in r["messages"]:
            for tc in m.get("tool_calls") or []:
                sql = sql_of(tc)
                if sql is None:
                    continue
                pairs.update((a, t) for a, t in aliases(sql).items() if a != t)
                outcomes.append(not results.get(tc.get("id"), "").startswith("ERROR"))
        if False in outcomes:
            with_error += 1
            if True in outcomes[outcomes.index(False):]:
                with_recovery += 1
    tables = {}
    for (a, t), n in pairs.most_common():
        tables.setdefault(a, Counter())[t] += n
    return {"examples": len(rows), "with_failed_query": with_error, "with_recovery": with_recovery,
            "alias_tables": {a: c.most_common(1)[0][0] for a, c in tables.items()},
            "alias_uses": {a: sum(c.values()) for a, c in tables.items()},
            "aliases_consistent": all(len(c) == 1 for c in tables.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+", help="evaluation names as logged by run_eval.py (e.g. vllm-qwen3-4b-sft-n3-t0)")
    ap.add_argument("--db", default=str(DATA / "factory.db"), help="the evaluation database (for the schema)")
    ap.add_argument("--train", nargs="*", help="training files to check (default: data/sft_gold.jsonl and "
                    "data/sft_distill_*.jsonl)")
    args = ap.parse_args()
    os.environ.setdefault("WEAVE_PRINT_CALL_LINK", "false")
    import weave

    tables = schema(Path(args.db))
    client = weave.init(WEAVE_PROJECT)
    out = {"evals": {}, "training": {}}
    for name in args.evals:
        out["evals"][name] = eval_errors(client, name, tables) | {"ended": how_failures_ended(name)}
        e = out["evals"][name]
        print(f"{name}: {e.get('run_sql_errors')} run_sql errors of {e.get('run_sql')} -> {e.get('by_kind')}")
    train = [Path(p) for p in args.train] if args.train else \
        [DATA / "sft_gold.jsonl"] + sorted(DATA.glob("sft_distill_*.jsonl"))
    for p in train:
        if p.exists():
            out["training"][p.name] = training_check(p)
            print(f"{p.name}: {out['training'][p.name]}")
    (RESULTS / "tool_errors.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", RESULTS / "tool_errors.json")


if __name__ == "__main__":
    main()
