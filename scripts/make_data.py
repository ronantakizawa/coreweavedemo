"""Build the databases and question splits (offline, no API keys needed).

Splits (disjoint by question text):
  data/factory_eval.jsonl     held-out evaluation set on the customer DB (never trained on)
  data/factory_traffic.jsonl  simulated production questions on the customer DB (source of mined failures)
  data/logistics_train.jsonl  training prompts on a different company's DB
  data/logistics_val.jsonl    validation prompts for choosing the SFT checkpoint
  data/sft_gold.jsonl         SFT demonstrations (tool-calling trajectories) built from logistics_train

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
    with open(DATA_DIR / name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows")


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
        text, info = execute_tool(path, name, args)
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": text})
    rows = info["rows"]
    fmt = lambda x: round(x, 4) if isinstance(x, float) else x  # noqa: E731
    if len(rows) == 1 and len(rows[0]) == 1:
        body = f"結果は {fmt(rows[0][0])} です。"
    else:
        body = "結果は次のとおりです。\n" + "\n".join("- " + " / ".join(str(fmt(x)) for x in row) for row in rows)
    msgs.append({"role": "assistant", "content": f"{body}\n\n```sql\n{r['gold_sql']}\n```"})
    return {"messages": msgs, "tools": TOOLS}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for domain in ("factory", "logistics"):
        build_db(domain, DATA_DIR / f"{domain}.db")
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
