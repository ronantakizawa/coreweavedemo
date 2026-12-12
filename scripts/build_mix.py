"""Build the v3 training mix and three new test sets from real text-to-SQL data. Runs next to the databases.

Training data (data/sft_mix_v3.jsonl, W&B Artifact sft-mix-v3): agent trajectories in the same tool-calling format
as sft-gold, from
  - Spider train with MultiSpider's human Japanese (with_english_value) over the official Spider databases;
  - BIRD train with our Japanese translation (bird-ja; translations still flagged are left out), except the two
    manufacturing databases held out as a test (works_cycles, beer_factory);
  - the fiscal-calendar examples of sft-gold-v2 (our generator: no public dataset has 年度/四半期 questions),
    repeated so the rules keep their weight.
Every system prompt includes the glossary: the student is meant to run with it (v2, trained without it, got worse
with it). Each trajectory: list_tables, get_schema for each table the SQL uses, run_sql with the gold SQL, and an
answer with the result and the SQL, with tool outputs exactly as the agent sees them when serving. The gold SQL is
rewritten with double-quoted identifiers (the style the system prompt asks for) only if it returns the same rows.
Questions whose gold SQL fails, times out (10 s) or returns nothing are dropped.

Tests (data/<name>.jsonl, run_eval.py --split <name>), on databases kept out of training, with one exception below:
  spider_dev_ja     Spider dev, human Japanese (981 of its 1,034 questions kept)
  bird_dev_ja       BIRD dev 2025-11-06, our translation (unflagged); category = BIRD difficulty
  manufacturing_ja  BIRD's works_cycles (a bicycle maker) and beer_factory (unflagged): human-written business
                    questions, translated; category = database
The exception: BIRD dev's formula_1 (170 of bird_dev_ja's 1,480 questions) is the same database as Spider train's
formula_1, which has 64 training examples (in sft-mix-v3, and so in v3.1). Spider dev and the manufacturing test
share no database with training. Leaving formula_1 out moves each model's BIRD dev accuracy by less than 1 point.

Where it sits: `make v3-sources` (fetch_inputs.py) fetches MultiSpider, BIRD dev's questions and our translation;
`fetch_inputs.py test-dbs --all` fetches every Spider and BIRD database. This script, run with --log, logs the
mix and the test sets; extend_mix.py then adds the v3.1 examples to sft-mix-v3 (sft-mix-v3.1, the mix
train_sft_serverless.py trained on), and run_eval.py evaluates on the test sets. Counts kept and dropped (with the
reason) per source go to results/mix_v3_stats.json.

Usage (paths as fetch_inputs.py writes them; README, Rebuild the data):
  python scripts/build_mix.py --spider-db DIR --multispider DIR --bird-train-db DIR --bird-dev-db DIR \
      --bird-ja DIR --bird-dev-json FILE [--calendar-repeat 5] [--limit N] [--log]
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ja_sql.agent import GLOSSARY, SYSTEM, TOOLS, _get_schema, _list_tables, json_default  # noqa: E402
from ja_sql.sqlcheck import nontrivial, run_sql  # noqa: E402

DATA = ROOT / "data"
SYS = SYSTEM + GLOSSARY  # the v3 system prompt: the agent's prompt plus the glossary, as when it is served
# Spider and BIRD each split train and dev by database, so a dev database is never one of the same benchmark's
# training databases. These two BIRD training databases are also kept out of training: the manufacturing test.
HOLD_OUT = ("works_cycles", "beer_factory")
# The scorer re-runs the gold query under load with the 10 s limit; a test whose gold already takes 5 s
# alone could time out there, so it is left out (and counted).
SLOW_TEST_S = 5.0


def known_names(path: str) -> set[str]:
    """Every table and column name of the database, lower-case."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")]
        # chr(34) is the double quote: a quote inside a table name is doubled to escape it
        cols = {c[1].lower() for t in tables
                for c in con.execute(f'PRAGMA table_info("{t.replace(chr(34), chr(34) * 2)}")')}
        return cols | {t.lower() for t in tables}
    finally:
        con.close()


def strings_as_strings(tree: exp.Expression, names: set[str]) -> exp.Expression:
    """Spider writes string values in double quotes ("France"), which SQLite reads as a string only because no
    column has that name. Turn those into real string literals, so the model learns 'France' (strings) vs
    "country" (identifiers), as the system prompt asks. Names of the database or aliases of the query stay."""
    aliases = {a.alias.lower() for a in tree.find_all(exp.Alias, exp.TableAlias, exp.CTE) if a.alias}

    def fix(node):
        """A bare double-quoted name that names no table or column of the database, nor an alias of the query,
        is a string value."""
        if (isinstance(node, exp.Column) and not node.table and node.this.quoted
                and node.name.lower() not in names | aliases):
            return exp.Literal.string(node.name)
        return node
    return tree.transform(fix)


def quoted(sql: str, path: str) -> tuple[str, list | None, list, str | None, float]:
    """(sql, rows, columns, error, seconds): the gold SQL rewritten with double-quoted identifiers and
    single-quoted strings, if the rewrite returns exactly the same rows; else the original."""
    t0 = time.perf_counter()
    rows, cols, err = run_sql(path, sql)  # the original gold SQL: its rows are the reference for the rewrite
    secs = time.perf_counter() - t0
    if err:
        return sql, None, [], err, secs
    try:
        tree = strings_as_strings(sqlglot.parse_one(sql, read="sqlite"), known_names(path))
        new = tree.sql(dialect="sqlite", identify=True)  # identify=True double-quotes every identifier
    except Exception:  # noqa: BLE001 - unparseable for sqlglot: keep the original
        return sql, rows, cols, None, secs
    rows2, cols2, err2 = run_sql(path, new)
    return (new, rows2, cols2, None, secs) if err2 is None and rows2 == rows else (sql, rows, cols, None, secs)


def tables_in(sql: str, names: list[str]) -> list[str]:
    """The database's tables the SQL reads, in order of appearance (CTE names are not tables)."""
    lower = {n.lower(): n for n in names}
    found = []
    try:
        for t in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Table):
            n = lower.get(t.name.lower())
            if n and n not in found:
                found.append(n)
    except Exception:  # noqa: BLE001
        pass
    # nothing parsed: fall back to the database's table names that appear as whole words in the SQL
    return found or [n for n in names if re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", sql, re.I)]


def answer(rows: list, sql: str) -> str:
    """The final assistant message, in the format the system prompt asks for: the result (one value, or the
    first 20 rows and a count of the rest) in Japanese, then the SQL in a ```sql block."""
    # floats to 4 decimals, BLOBs as their size
    fmt = lambda x: round(x, 4) if isinstance(x, float) else json_default(x) if isinstance(x, bytes) else x  # noqa: E731
    if len(rows) == 1 and len(rows[0]) == 1:
        body = f"結果は {fmt(rows[0][0])} です。"
    else:
        body = "結果は次のとおりです。\n" + "\n".join("- " + " / ".join(str(fmt(x)) for x in r) for r in rows[:20])
        if len(rows) > 20:
            body += f"\n（ほか {len(rows) - 20} 行）"
    return f"{body}\n\n```sql\n{sql}\n```"


def build(item: dict) -> dict:
    """One item -> {"ok", "reason", "traj" (training) or "test" (test item)}.

    Runs in a worker process of main's Pool, so it only takes and returns plain data."""
    path = item["path"]
    if not os.path.exists(path):
        return {"ok": False, "reason": "no database"}
    sql, rows, cols, err, secs = quoted(item["sql"], path)
    if err:
        # run_sql stops a query after 10 s, and SQLite reports that as "interrupted"
        return {"ok": False, "reason": "timeout" if "interrupted" in err.lower() else "gold sql error"}
    if not nontrivial(rows):
        # an empty (or all-NULL) gold result would match any empty prediction
        return {"ok": False, "reason": "empty or trivial result"}
    if item["kind"] == "test" and secs > SLOW_TEST_S:
        return {"ok": False, "reason": f"gold slower than {SLOW_TEST_S:.0f} s"}
    # A test row in run_eval.py's format: each question is its own key; rows are compared in order only when the
    # gold SQL sorts them.
    if item["kind"] == "test":
        return {"ok": True, "test": {"id": item["id"], "db": path, "category": item["category"], "key": item["id"],
                                     "question": item["question"], "gold_sql": sql,
                                     "ordered": "order by" in sql.lower()}}
    # A training trajectory: list_tables, get_schema for each table the SQL reads, run_sql with the gold SQL, then
    # the answer. The tool outputs come from the functions the agent's tools call, so training text matches serving.
    names = json.loads(_list_tables(path))
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": item["question"]}]
    calls = [("list_tables", "{}", _list_tables(path))]
    calls += [("get_schema", json.dumps({"table": t}, ensure_ascii=False), _get_schema(path, t))
              for t in tables_in(sql, names)]
    # the result as execute_tool formats it: columns, the first 20 rows and the row count
    calls.append(("run_sql", json.dumps({"sql": sql}, ensure_ascii=False),
                  json.dumps({"columns": cols, "rows": rows[:20], "row_count": len(rows)}, ensure_ascii=False,
                             default=json_default)))
    # each step: an assistant message with one tool call, then the tool's reply under the same call id
    for i, (name, args, text) in enumerate(calls, start=1):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": text})
    msgs.append({"role": "assistant", "content": answer(rows, sql)})
    return {"ok": True, "traj": {"messages": msgs, "tools": TOOLS, "source": item["source"], "db_id": item["db_id"]}}


def with_hint(question: str, evidence: str) -> str:
    """BIRD's external-knowledge hint (English) after the Japanese question, as a note."""
    return f"{question}\n（参考: {evidence}）" if evidence else question


def items(a) -> list[dict]:
    """Every source question as a work item for build(): Spider train and BIRD train for training (except the
    held-out databases, which become the manufacturing test), Spider dev and BIRD dev as tests."""
    out = []
    spider = lambda db: str(Path(a.spider_db) / db / f"{db}.sqlite")  # noqa: E731
    for i, r in enumerate(json.loads((Path(a.multispider) / "train_ja.json").read_text())):
        out.append({"kind": "train", "source": "spider", "db_id": r["db_id"], "path": spider(r["db_id"]),
                    "question": r["question"], "sql": r["query"], "id": f"spider-train-{i}"})
    for i, r in enumerate(json.loads((Path(a.multispider) / "dev_ja.json").read_text())):
        out.append({"kind": "test", "split": "spider_dev_ja", "category": "spider", "db_id": r["db_id"],
                    "path": spider(r["db_id"]), "question": r["question"], "sql": r["query"], "id": f"spider-dev-{i}"})
    for line in (Path(a.bird_ja) / "bird_train.qingqiu.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["flags"]:  # a translation still flagged by the checks is left out of training and tests
            continue
        held = r["db_id"] in HOLD_OUT
        out.append({"kind": "test" if held else "train", "split": "manufacturing_ja", "category": r["db_id"],
                    "source": "bird", "db_id": r["db_id"], "path": str(Path(a.bird_train_db) / r["db_id"] / f"{r['db_id']}.sqlite"),
                    "question": with_hint(r["ja"], r["evidence"]), "sql": r["sql"], "id": r["id"]})
    dev = json.loads(Path(a.bird_dev_json).read_text())
    for line in (Path(a.bird_ja) / "bird_dev.qingqiu.jsonl").read_text().splitlines():
        r = json.loads(line)
        src = dev[int(r["id"].rsplit("-", 1)[1])]  # bird-dev-<index in dev.json>
        assert src["question"] == r["question"], f"{r['id']} does not match dev.json"
        if not r["flags"]:
            out.append({"kind": "test", "split": "bird_dev_ja", "category": src["difficulty"], "db_id": r["db_id"],
                        "path": str(Path(a.bird_dev_db) / r["db_id"] / f"{r['db_id']}.sqlite"),
                        "question": with_hint(r["ja"], r["evidence"]), "sql": r["sql"], "id": r["id"]})
    return out


def main() -> None:
    """Build every item in parallel, write the training mix and the test sets, and report the counts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("spider-db", "multispider", "bird-train-db", "bird-dev-db", "bird-ja", "bird-dev-json"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--calendar-repeat", type=int, default=5, help="copies of the 166 fiscal-calendar examples")
    ap.add_argument("--limit", type=int, help="first N items of each source (smoke test)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--log", action="store_true", help="log the Artifacts sft-mix-v3 and text2sql-tests-ja")
    a = ap.parse_args()
    todo = items(a)
    if a.limit:  # the first N items of each source and test set
        seen, kept = Counter(), []
        for it in todo:
            group = (it["kind"], it.get("split"), it.get("source"))
            seen[group] += 1
            if seen[group] <= a.limit:
                kept.append(it)
        todo = kept
    # Worker processes (one per CPU by default): every item runs its gold SQL (twice when the rewrite parses), up to
    # 10 s a query.
    with mp.Pool(a.workers) as pool:
        done = pool.map(build, todo, chunksize=8)
    stats = Counter()  # (source or test set, "kept" or the reason it was dropped) -> count
    train, tests = [], {}
    for it, res in zip(todo, done):
        group = it["source"] if it["kind"] == "train" else it["split"]
        stats[(group, "kept" if res["ok"] else res["reason"])] += 1
        if res["ok"] and it["kind"] == "train":
            train.append(res["traj"])
        elif res["ok"]:
            tests.setdefault(it["split"], []).append(res["test"])
    # sft-gold-v2's 166 fiscal-calendar examples (logistics database; make_sft_v2.py), repeated --calendar-repeat
    # times so they keep their weight among about 15,000 real examples
    calendar = []
    for line in (DATA / "sft_gold_v2.jsonl").read_text().splitlines():
        ex = json.loads(line)
        ex["messages"][0] = {"role": "system", "content": SYS}  # the glossary, as everywhere in v3
        calendar.append(ex | {"source": "calendar", "db_id": "logistics"})
    train += calendar * a.calendar_repeat
    stats[("calendar", "kept")] = len(calendar) * a.calendar_repeat
    (DATA / "sft_mix_v3.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in train))
    for split, rows in tests.items():
        (DATA / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {f"{g}/{k}": v for (g, k), v in sorted(stats.items())}
    summary["train_examples"] = len(train)
    summary |= {f"test/{s}": len(r) for s, r in tests.items()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "mix_v3_stats.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(f"{k:45s} {v}")
    if a.log:
        log(summary, tests)


def log(summary: dict, tests: dict) -> None:
    """Version the mix and the test sets as dataset Artifacts, with their sources as the run's inputs (lineage)."""
    import wandb
    from _common import ENTITY, PROJECT, use_if_logged
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-prep", name="sft-mix-v3",
                     config={"hold_out": list(HOLD_OUT), "system_prompt": "SYSTEM + GLOSSARY"})
    # inputs: our BIRD translation, the calendar examples, and the public sources (MultiSpider, BIRD dev)
    for src in ("bird-ja:latest", "sft-gold-v2:latest", "text2sql-sources:latest"):
        use_if_logged(run, src)
    mix = wandb.Artifact("sft-mix-v3", type="dataset", metadata=summary,
                         description="v3 training mix: Spider (human Japanese) + BIRD (translated) + fiscal-calendar "
                                     "examples, as tool-calling trajectories with the glossary in the system prompt")
    mix.add_file(str(DATA / "sft_mix_v3.jsonl"))
    run.log_artifact(mix)
    t = wandb.Artifact("text2sql-tests-ja", type="dataset", metadata={s: len(r) for s, r in tests.items()},
                       description="Japanese test sets on databases unseen in training: Spider dev (human Japanese), "
                                   "BIRD dev (translated), manufacturing (BIRD works_cycles, beer_factory)")
    for s in tests:
        t.add_file(str(DATA / f"{s}.jsonl"))
    run.log_artifact(t)
    run.summary.update(summary)
    run.finish()


if __name__ == "__main__":
    main()
