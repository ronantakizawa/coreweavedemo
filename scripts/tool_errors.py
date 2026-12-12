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

This is how the first 4B student's failure was found: 227 of its 351 queries failed with "no such column", on table
aliases copied from the training SQL. That led to the data fix sft-gold-v2 (make_sft_v2.py). Weave is read with its
Python client (weave.init, then client.get_calls filtered by op name and trace id); mcp_loop.py asks the same
question through the W&B MCP server.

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

# SQL words that can follow a table name, so they are never read as its alias (FROM t WHERE ...)
STOP = {"on", "where", "join", "left", "right", "inner", "outer", "cross", "natural", "group", "order", "limit",
        "using", "union", "having"}
# FROM or JOIN, then the table (a bare word, or double-quoted with "" for a quote inside), then an optional alias,
# with or without AS; case-insensitive
TABLE_REF = re.compile(r'\b(?:FROM|JOIN)\s+("(?:[^"]|"")+"|\w+)(?:\s+(?:AS\s+)?([A-Za-z_]\w*))?', re.I)
# SQLite's "no such column: [alias.]column": group 1 the alias (None when unqualified), group 2 the column
NO_COLUMN = re.compile(r"no such column: (?:([^\s.]+)\.)?(\S+)")


def schema(db: Path) -> dict[str, set[str]]:
    """Table -> its column names, read from the evaluation database (opened read-only)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        # PRAGMA table_info rows are (cid, name, type, notnull, default, pk): r[1] is the column name
        return {t: {r[1] for r in con.execute(f'PRAGMA table_info("{t}")')} for t in tables}
    finally:
        con.close()


def aliases(sql: str) -> dict[str, str]:
    """alias -> table for the tables in a query's FROM/JOIN clauses (a table without an alias maps to itself)."""
    out = {}
    for table, alias in TABLE_REF.findall(sql):
        table = table.strip('"').replace('""', '"')
        out[table] = table  # a table can always be referred to by its own name
        if alias and alias.lower() not in STOP:
            out[alias] = table
    return out


def classify(sql: str, error: str, tables: dict[str, set[str]]) -> str:
    """One run_sql error -> a kind from the module docstring, by checking the query's aliases against the schema."""
    m = NO_COLUMN.search(error)
    if not m:
        return "other"
    alias, col = m.group(1), m.group(2).strip('"')
    known = any(col in cols for cols in tables.values())  # is col a column of some table in the database?
    if alias is None:
        return "other" if known else "unknown_column"  # unqualified and known: ambiguous or a typo elsewhere
    alias = alias.strip('"')
    refs = aliases(sql)
    if alias not in refs:
        return "undefined_alias"
    # the alias names a table that lacks this column, though another table has it: the v1 student's typical error
    return "column_on_wrong_table" if known and col not in tables.get(refs[alias], set()) else (
        "unknown_column" if not known else "other")


def eval_errors(client, name: str, tables: dict[str, set[str]]) -> dict:
    """Find the latest Weave evaluation called name and classify every failed run_sql call in its trace."""
    ent, proj = WEAVE_PROJECT.split("/")
    # Calls are filtered by op reference URI; ":*" matches every version of the op. columns limits the fields the
    # server returns. run_eval.py's EvaluationLogger names each evaluation <config>-t<trial>.
    evals = [c for c in client.get_calls(filter={"op_names": [f"weave:///{ent}/{proj}/op/Evaluation.evaluate:*"]},
                                         columns=["display_name", "trace_id", "started_at"])
             if c.display_name == name]
    if not evals:
        return {"error": f"no Weave evaluation named {name}"}
    ev = max(evals, key=lambda c: c.started_at)  # the latest evaluation with this name
    # every tool call in that trace: all questions, all samples (each agent run nests under the evaluation)
    calls = list(client.get_calls(filter={"op_names": [f"weave:///{ent}/{proj}/op/execute_tool:*"],
                                          "trace_ids": [ev.trace_id]}, columns=["inputs", "output"]))
    sql_calls = [c for c in calls if c.inputs.get("name") == "run_sql"]
    errors = []
    for c in sql_calls:
        # execute_tool returns (text for the model, info for scoring); Weave stores the tuple as a list
        text, info = (c.output or ["", {}])[0], (c.output or ["", {}])[1]
        if isinstance(info, dict) and info.get("error"):
            # the SQL from the info, else from the call's JSON arguments
            errors.append((info.get("sql") or json.loads(c.inputs.get("args_json") or "{}").get("sql", ""), str(text)))
    kinds = Counter(classify(sql, err, tables) for sql, err in errors)
    messages = Counter(err.removeprefix("ERROR: ")[:120] for _, err in errors)  # the most common messages
    return {"trace_id": ev.trace_id, "tool_calls": len(calls), "run_sql": len(sql_calls), "run_sql_errors": len(errors),
            "by_kind": dict(kinds.most_common()), "top_errors": messages.most_common(5),
            "example": {"sql": errors[0][0], "error": errors[0][1]} if errors else None}


def how_failures_ended(name: str, samples: int = 3) -> dict | None:
    """From the results file: tool errors and steps per sample among answers that ended without working SQL."""
    path = RESULTS / (re.sub(r"-t(\d+)$", r"_t\1", name) + ".jsonl")  # <config>-t<k> -> results/<config>_t<k>.jsonl
    if not path.exists():
        return None
    recs = read_jsonl(path)
    failed = [r for r in recs if not r.get("sql")]
    if not failed:
        return {"answers": len(recs), "without_sql": 0}
    # A record's counts are totals over its samples (agent.run_voted sums them), hence the division by samples.
    # truncated: generations cut off at the token limit.
    return {"answers": len(recs), "without_sql": len(failed),
            "failure_types": dict(Counter(r["failure_type"] for r in failed)),
            "tool_errors_per_sample": sum(r["tool_errors"] for r in failed) / (samples * len(failed)),
            "steps_per_sample": sum(r["steps"] for r in failed) / (samples * len(failed)),
            "truncated": sum(bool(r["truncated"]) for r in failed)}


def sql_of(call: dict) -> str | None:
    """The SQL of a run_sql tool call in a training example, else None (arguments: a JSON string or a dict)."""
    if call["function"]["name"] != "run_sql":
        return None
    args = call["function"]["arguments"]
    return (json.loads(args) if isinstance(args, str) else args).get("sql", "")


def training_check(path: Path) -> dict:
    """What one training file teaches about SQL: how many examples show a failed query, how many show a fix after
    it, and which table each alias stands for. The first training data (sft_gold) had no failed query and used
    each alias for one table only: a student could learn the letters instead of the schema, and saw no fix to copy."""
    rows = read_jsonl(path)
    with_error = with_recovery = 0
    pairs = Counter()  # (alias, table) -> uses, over the whole file
    for r in rows:
        # each tool result by the id of the call it answers
        results = {m.get("tool_call_id"): str(m.get("content", "")) for m in r["messages"] if m.get("role") == "tool"}
        outcomes = []  # True = a run_sql that worked, False = one that failed, in order
        for m in r["messages"]:
            for tc in m.get("tool_calls") or []:
                sql = sql_of(tc)
                if sql is None:
                    continue
                pairs.update((a, t) for a, t in aliases(sql).items() if a != t)  # real aliases only
                outcomes.append(not results.get(tc.get("id"), "").startswith("ERROR"))
        if False in outcomes:
            with_error += 1
            if True in outcomes[outcomes.index(False):]:  # a working query after the first failure: a recovery
                with_recovery += 1
    tables = {}  # alias -> Counter of the tables it stands for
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
    os.environ.setdefault("WEAVE_PRINT_CALL_LINK", "false")  # don't print a Weave link for every call
    import weave

    tables = schema(Path(args.db))  # one schema for all the evaluations named: they must all have run on --db
    client = weave.init(WEAVE_PROJECT)  # the Weave client of <entity>/<project>, for get_calls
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
