"""Build the databases and question splits (offline, no API keys needed).

Splits (disjoint by question text):
  data/factory_eval.jsonl     held-out evaluation set on the customer DB (never trained on)
  data/factory_traffic.jsonl  simulated production questions on the customer DB (source of mined failures)
  data/logistics_train.jsonl  training prompts on a different company's DB
  data/logistics_val.jsonl    validation prompts for choosing the SFT checkpoint
  data/sft_gold.jsonl         SFT demonstrations (tool-calling trajectories) built from logistics_train

Leakage design: the factory (customer) database holds the test and traffic questions; the logistics database
(another company, the same shape, other names) holds the training and validation questions. Within a database the
split is by query key (category + parameters), so one query in two phrasings can't land in two splits. Traffic can
become training data (mine_failures.py), so the eval and traffic keys are asserted disjoint.

Every random choice is seeded, so each run writes identical files (data/*.db and data/*.jsonl are not in git;
`make data` runs this first). log_data.py versions them as W&B Artifacts; run_eval.py evaluates on factory_eval;
make_sft_v2.py and build_distill.py start from logistics_train; simulate_traffic.py samples factory_traffic.

Usage: python scripts/make_data.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ja_sql.agent import DATA_DIR, GLOSSARY, SYSTEM, TOOLS, db_path, execute_tool  # noqa: E402
from ja_sql.db import build_db  # noqa: E402
from ja_sql.questions import enumerate_questions, split_by_key  # noqa: E402
from ja_sql.sqlcheck import nontrivial, run_sql  # noqa: E402


def validated(db: str, rows: list[dict], exclude: set[str]) -> list[dict]:
    """The questions whose gold SQL runs and returns a non-trivial result, numbered <db>-0000, <db>-0001, ...

    An empty gold result would match any empty prediction, so those questions are dropped. Questions whose text is
    in exclude are skipped (every call here passes an empty set)."""
    out = []
    for i, r in enumerate(rows):
        if r["question"] in exclude:
            continue
        gold, _, err = run_sql(db_path(db), r["gold_sql"])
        if err or not nontrivial(gold):
            print(f"  drop ({err or 'empty'}): {r['question']}")
            continue
        out.append({"id": f"{db}-{len(out):04d}", "db": db, **r})
    return out


def write(name: str, rows: list[dict]) -> None:
    """One JSON object per line, Japanese kept readable (ensure_ascii=False)."""
    with open(DATA_DIR / name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows")


# The double-quoted table names after FROM or JOIN in a gold query (make_sft_v2.py imports it too)
TABLE_RE = re.compile(r'(?:FROM|JOIN)\s+"([^"]+)"')


def gold_trajectory(r: dict) -> dict:
    """A correct tool-use demonstration: list tables, read the schema of each table the query uses,
    run the gold SQL, answer.

    The schema step matters: without it, SFT teaches the model to guess column names, which only
    works on the training database and hurts the held-out one.
    """
    path = db_path(r["db"])
    msgs = [{"role": "system", "content": SYSTEM},  # no glossary: the model must learn the rules
            {"role": "user", "content": r["question"]}]
    calls = [("list_tables", "{}")]
    for table in dict.fromkeys(TABLE_RE.findall(r["gold_sql"])):
        calls.append(("get_schema", json.dumps({"table": table}, ensure_ascii=False)))
    calls.append(("run_sql", json.dumps({"sql": r["gold_sql"]}, ensure_ascii=False)))
    info = {}
    for i, (name, args) in enumerate(calls, start=1):
        # the real tool output, exactly what the agent sees when serving
        text, info = execute_tool(path, name, args)
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": text})
    rows = info["rows"]  # the gold result, from the last call (run_sql)
    fmt = lambda x: round(x, 4) if isinstance(x, float) else x  # noqa: E731
    if len(rows) == 1 and len(rows[0]) == 1:
        body = f"結果は {fmt(rows[0][0])} です。"
    else:
        body = "結果は次のとおりです。\n" + "\n".join("- " + " / ".join(str(fmt(x)) for x in row) for row in rows)
    msgs.append({"role": "assistant", "content": f"{body}\n\n```sql\n{r['gold_sql']}\n```"})
    return {"messages": msgs, "tools": TOOLS}


def main() -> None:
    """Build both databases, enumerate and split the questions, keep the valid ones, and write every file."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for domain in ("factory", "logistics"):
        build_db(domain, DATA_DIR / f"{domain}.db")  # seeded: the same rows on every run
    # Customer DB: held-out eval set and simulated production traffic, split by query key.
    fac = split_by_key(enumerate_questions("factory", seed=0), {"eval": 0.6, "traffic": 0.4}, seed=0)
    ev = validated("factory", fac["eval"], set())
    traffic = validated("factory", fac["traffic"], set())
    # Other company's DB: training prompts and validation prompts.
    lg = split_by_key(enumerate_questions("logistics", seed=1), {"train": 0.85, "val": 0.15}, seed=1)
    train = validated("logistics", lg["train"], set())
    val = validated("logistics", lg["val"], set())
    assert not ({r["key"] for r in ev} & {r["key"] for r in traffic}), "eval/traffic leak"
    write("factory_eval.jsonl", ev)
    write("factory_traffic.jsonl", traffic)
    write("logistics_train.jsonl", train)
    write("logistics_val.jsonl", val)
    write("sft_gold.jsonl", [gold_trajectory(r) for r in train])
    _ = GLOSSARY  # imported so a reader sees the prompt-fix alternative lives next to SYSTEM


if __name__ == "__main__":
    main()
