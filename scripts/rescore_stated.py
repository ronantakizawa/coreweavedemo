"""Re-score Claude Haiku 5.5's samples by the SQL each answer states, from the evaluation's Weave traces.

The harness scores a sample by its last run_sql that returned rows (agent.py; claude_code_agent.py does the same).
The open models end on their answer query. Haiku often checks its work after answering (the list of plants, the
dates' format, a grand total), and then the check is what gets scored. The system prompt asks every model to show
its SQL in a ```sql``` block of its answer, so this script also scores that SQL, the one the answer states, with the
lenient rule (rescore_lenient.py: some columns of the answer reproduce the gold result).

For each factory run of a Claude Code configuration, every claude_code_episode call in the trace of the newest
evaluation of that name (a sample: the question, its run_sql calls, the scored SQL and the final answer). Writes
results/stated/<name>_t<t>.jsonl, one line a sample: whether the scored SQL and the stated SQL return the gold result,
and whether an earlier run_sql did when the scored one doesn't. The W&B Report's open-vs-closed section reads them.

Usage: python scripts/rescore_stated.py [--name claude-haiku-5-5-glossary-n3] [--trials 3]
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor

from _common import DATA, RESULTS, WEAVE_PROJECT, read_jsonl
from ja_sql.agent import db_path
from ja_sql.sqlcheck import result_contains, run_sql


def contained(sql: str | None, item: dict) -> bool:
    """Does this SQL return the gold result under the lenient rule? No SQL, or an error, is never right."""
    if not sql:
        return False
    path = db_path(item["db"])
    gold, _, gerr = run_sql(path, item["gold_sql"])
    pred, _, perr = run_sql(path, sql)
    return gerr is None and perr is None and result_contains(gold, pred, item["ordered"])


def stated(answer: str) -> str | None:
    """The SQL an answer states: its last ```sql``` block, as the system prompt asks for."""
    blocks = re.findall(r"```sql\s*(.*?)```", answer or "", flags=re.S | re.I)
    return blocks[-1].strip() if blocks else None


def samples(client, evaluation: str) -> list[tuple[str, dict, list]]:
    """(question, result, tool calls) for every Claude Code sample of the newest evaluation with this name."""
    by_op = lambda op: {"$expr": {"$contains": {"input": {"$getField": "op_name"},  # noqa: E731
                                                "substr": {"$literal": op}}}}
    roots = client.get_calls(filter={"trace_roots_only": True}, limit=600, query=by_op("Evaluation.evaluate"),
                             sort_by=[{"field": "started_at", "direction": "desc"}])
    root = next(c for c in roots if c.display_name == evaluation)
    calls = client.get_calls(filter={"trace_ids": [root.trace_id]}, limit=5000,
                             query=by_op("/op/claude_code_episode:"))
    out = []
    for c in calls:
        result, log = json.loads(json.dumps(c.output, ensure_ascii=False, default=str))  # (result, tool calls)
        out.append((c.inputs["question"], result, log))
    return out


def rescore(sample: tuple[str, dict, list], item: dict) -> dict:
    question, result, log = sample
    queries = [x for x in log if x["tool"] == "run_sql"]
    scored_ok = contained(result["sql"], item)
    # an informative run_sql other than the scored one came before it (the scored one is the last informative)
    earlier_ok = not scored_ok and any(x["informative"] and contained(x["sql"], item) for x in queries)
    return {"id": item["id"], "category": item["category"], "run_sql": len(queries), "scored_sql": result["sql"],
            "stated_sql": stated(result["answer"]), "scored_ok": scored_ok,
            "stated_ok": contained(stated(result["answer"]), item), "earlier_ok": earlier_ok}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="claude-haiku-5-5-glossary-n3", help="results name of the configuration")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()
    import weave
    client = weave.init(WEAVE_PROJECT)
    items = {r["question"]: r for r in read_jsonl(DATA / "factory_eval.jsonl")}  # the factory questions are unique
    out_dir = RESULTS / "stated"
    out_dir.mkdir(exist_ok=True)
    for t in range(args.trials):
        got = samples(client, f"{args.name}-t{t}")  # results name -> evaluation name: ..._t0 -> ...-t0
        with ThreadPoolExecutor(8) as pool:
            rows = sorted(pool.map(lambda s: rescore(s, items[s[0]]), got), key=lambda r: r["id"])
        (out_dir / f"{args.name}_t{t}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                                                 for r in rows))
        n = len(rows)
        print(f"{args.name}_t{t}: {n} samples; scored SQL right {sum(r['scored_ok'] for r in rows) / n:.3f}, "
              f"stated SQL right {sum(r['stated_ok'] for r in rows) / n:.3f}, right before a scored check "
              f"{sum(r['earlier_ok'] for r in rows) / n:.3f}")


if __name__ == "__main__":
    main()
