"""Training data v2: the same 166 logistics questions as sft-gold, changed only where an earlier fine-tune failed on
the factory test:

  1. Alias variety. sft-gold always gives a table the same letter (s = 倉庫, f = 出荷実績, e = 遅延記録, ...), and the
     model learned the letters instead of the schema. Each example's SQL now gets new aliases, one style per
     example: none (table names), random letters, or t1/t2/...; every rewrite is checked by execution to return
     exactly the same rows, otherwise the original SQL is kept.
  2. Recovery. sft-gold has no failed query, so the model stopped after its first error. In about a third of the
     examples with a JOIN, the first query reads one column through another table's alias (the factory failure),
     gets the real SQLite error from the tool, and the next query fixes it, with a one-line note.

Everything else is unchanged: questions, tools, the schema steps, the answer format, the system prompt (no glossary).

Writes data/sft_gold_v2.jsonl and, unless --no-log, the dataset Artifact sft-gold-v2 (lineage: sft-gold -> v2).
build_mix.py reuses these 166 examples as the fiscal-calendar part of the training mix (sft-mix-v3, then v3.1, the
data of the report's fine-tune). Input: data/logistics_train.jsonl (make_data.py). `make data` runs this script with
--no-log; the seed fixes every random choice, so each run writes the same file.

Usage: python scripts/make_sft_v2.py [--seed 0] [--recovery 0.33] [--no-log]
"""
import argparse
import json
import random
import re
from collections import Counter

from _common import DATA, ENTITY, PROJECT, git_rev, read_jsonl, use_if_logged, write_jsonl
from ja_sql.agent import SYSTEM, TOOLS, db_path, execute_tool
from ja_sql.sqlcheck import run_sql
from make_data import TABLE_RE

# SQL words that can follow a table name, so they are never read as its alias (FROM t WHERE ...)
STOP = {"on", "where", "join", "left", "right", "inner", "outer", "cross", "natural", "group", "order", "limit",
        "using", "union", "having"}
# FROM or JOIN, then the table (a bare word, or double-quoted with "" for a quote inside), then an optional alias,
# with or without AS; case-insensitive
TABLE_REF = re.compile(r'\b(?:FROM|JOIN)\s+("(?:[^"]|"")+"|\w+)(?:\s+(?:AS\s+)?([A-Za-z_]\w*))?', re.I)

LETTERS = "abcdefghjkmnpqrstuvwxyz"  # single letters are never SQL keywords


def aliases(sql: str) -> dict[str, str]:
    """alias -> table for the tables in a query's FROM/JOIN clauses (a table without an alias maps to itself)."""
    out = {}
    for table, alias in TABLE_REF.findall(sql):
        table = table.strip('"').replace('""', '"')
        out[table] = table  # a table can always be referred to by its own name
        if alias and alias.lower() not in STOP:
            out[alias] = table
    return out


def realias(sql: str, style: str, rng: random.Random) -> str:
    """The same query with new table aliases: 'none' (qualify with table names), 'letters' or 'numbered' (t1, t2)."""
    old = {a: t for a, t in aliases(sql).items() if a != t}  # alias -> table (tables without an alias excluded)
    if not old:
        return sql
    if style == "letters":
        new = dict(zip(old, rng.sample(LETTERS, len(old))))
    elif style == "numbered":
        new = {a: f"t{i}" for i, a in enumerate(old, start=1)}
    else:
        new = {a: None for a in old}
    out = sql
    for a, t in old.items():  # declarations are anchored on their table name, so one at a time is safe
        decl = re.compile(rf'("{re.escape(t)}")\s+(?:AS\s+)?{re.escape(a)}\b', re.I)
        out = decl.sub(rf"\1 {new[a]}" if new[a] else r"\1", out, count=1)
    # References in one pass: renaming one at a time breaks when a new alias equals an old one not yet renamed
    # (f -> s, then s -> u would rename both).
    ref = re.compile(r'(?<![\w"])(' + "|".join(re.escape(a) for a in sorted(old, key=len, reverse=True)) + r')\.')
    return ref.sub(lambda m: f"{new[m.group(1)]}." if new[m.group(1)] else f'"{old[m.group(1)]}".', out)


def same_rows(path: str, a: str, b: str) -> bool:
    """Both queries run and return the same rows in the same order: the check every rewrite must pass."""
    ra, _, ea = run_sql(path, a)
    rb, _, eb = run_sql(path, b)
    return not ea and not eb and ra == rb


def wrong_alias(sql: str, path: str, tables: dict[str, set[str]], rng: random.Random):
    """A realistic failing variant: one qualified column read through another table of the query. Returns
    (faulty sql, column, right qualifier, wrong qualifier) or None."""
    refs = aliases(sql)
    quals = {q: t for q, t in refs.items()}  # alias or table name -> table
    # every qualified column reference, as (qualifier, column): f."出荷数" or "出荷実績"."出荷数"
    uses = re.findall(r'(?<![\w"])("?[^\s."(),]+"?)\."([^"]+)"', sql)
    rng.shuffle(uses)  # try them in a random (seeded) order
    for q, col in uses:
        right = q.strip('"')
        if right not in quals:
            continue
        # qualifiers of the query's other tables that lack this column, so the query is sure to fail
        others = [o for o, t in quals.items() if t != quals[right] and col not in tables.get(t, set())
                  and (o != t or not any(a != t2 and t2 == t for a, t2 in quals.items()))]  # aliased tables only by alias
        if not others:
            continue
        wrong = rng.choice(others)
        wq = f'"{wrong}"' if wrong == quals[wrong] else wrong  # a table name is quoted, as in the gold SQL
        faulty = sql.replace(f'{q}."{col}"', f'{wq}."{col}"', 1)  # only the first use
        _, _, err = run_sql(path, faulty)
        # kept only if SQLite really fails the way the student did on the factory test
        if err and "no such column" in err:
            return faulty, col, q, wq
    return None


def trajectory(r: dict, sql: str, fault=None) -> dict:
    """gold_trajectory with the given SQL and, optionally, a failed query first (real tool outputs throughout)."""
    path = db_path(r["db"])
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}]
    calls = [("list_tables", "{}", None)]
    for table in dict.fromkeys(TABLE_RE.findall(r["gold_sql"])):
        calls.append(("get_schema", json.dumps({"table": table}, ensure_ascii=False), None))
    if fault:
        faulty, col, right, wrong = fault
        calls.append(("run_sql", json.dumps({"sql": faulty}, ensure_ascii=False), None))
        # the note before the fixed query: "<col> is a column of <right>, so refer to it through <right>, not <wrong>."
        note = f"{col} は {right.strip(chr(34))} の列なので、{wrong.strip(chr(34))} ではなく {right.strip(chr(34))} で参照します。"
        calls.append(("run_sql", json.dumps({"sql": sql}, ensure_ascii=False), note))
    else:
        calls.append(("run_sql", json.dumps({"sql": sql}, ensure_ascii=False), None))
    info = {}
    for i, (name, args, note) in enumerate(calls, start=1):
        # the real tool output, including the real SQLite error for the faulty query
        text, info = execute_tool(path, name, args)
        msgs.append({"role": "assistant", "content": note, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": text})
    rows = info["rows"]
    fmt = lambda x: round(x, 4) if isinstance(x, float) else x  # noqa: E731
    if len(rows) == 1 and len(rows[0]) == 1:
        body = f"結果は {fmt(rows[0][0])} です。"
    else:
        body = "結果は次のとおりです。\n" + "\n".join("- " + " / ".join(str(fmt(x)) for x in row) for row in rows)
    msgs.append({"role": "assistant", "content": f"{body}\n\n```sql\n{sql}\n```"})
    return {"messages": msgs, "tools": TOOLS}


def schema(path: str) -> dict[str, set[str]]:
    """table -> its column names, to find the tables that lack a column."""
    import sqlite3
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        ts = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: {r[1] for r in con.execute(f'PRAGMA table_info("{t}")')} for t in ts}
    finally:
        con.close()


def main() -> None:
    """Rewrite each sft-gold example's aliases, add a failed-query recovery to about a third of the examples with a
    JOIN, write data/sft_gold_v2.jsonl, print the alias statistics and log the Artifact."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recovery", type=float, default=0.33, help="share of JOIN examples that get a failed query first")
    ap.add_argument("--no-log", action="store_true", help="write the file only, no W&B Artifact")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    src = read_jsonl(DATA / "logistics_train.jsonl")
    styles = ["none", "letters", "numbered"]
    out, stats = [], Counter()
    for i, r in enumerate(src):
        path = db_path(r["db"])
        style = styles[i % 3]  # the three styles in turn: a third of the examples each
        sql = realias(r["gold_sql"], style, rng)
        # fail closed: a rewrite that changes the result is rejected and the original SQL stays
        if sql != r["gold_sql"] and not same_rows(path, r["gold_sql"], sql):
            stats["rewrite_rejected"] += 1
            sql = r["gold_sql"]
        stats[f"style_{style if sql != r['gold_sql'] else 'unchanged'}"] += 1
        fault = None
        # only a query over two or more tables can read a column through the wrong one
        if len(set(aliases(sql).values())) > 1 and rng.random() < args.recovery:
            fault = wrong_alias(sql, path, schema(path), rng)
            stats["recovery" if fault else "recovery_not_possible"] += 1
        out.append(trajectory(r, sql, fault))
    write_jsonl(DATA / "sft_gold_v2.jsonl", out)
    # The evidence for fix 1: (alias, table) pairs in v1's SQL vs in v2's run_sql calls, and how many letters
    # stand for more than one table in v2 (in v1 none does).
    old = Counter((a, t) for r in src for a, t in aliases(r["gold_sql"]).items() if a != t)
    new = Counter()
    for ex in out:
        for m in ex["messages"]:
            for tc in m.get("tool_calls") or []:
                if tc["function"]["name"] == "run_sql":
                    new.update((a, t) for a, t in aliases(json.loads(tc["function"]["arguments"])["sql"]).items() if a != t)
    per_alias = Counter(a for a, _ in new)
    print(f"wrote data/sft_gold_v2.jsonl: {len(out)} examples; {dict(stats)}")
    print(f"aliases: v1 used {len(old)} (alias, table) pairs, each letter always one table; v2 uses {len(new)} pairs, "
          f"{sum(1 for a in per_alias if len({t for (b, t) in new if b == a}) > 1)} letters name more than one table")
    if args.no_log:
        return
    import wandb
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-prep", name="sft-gold-v2",
                     config={"seed": args.seed, "recovery": args.recovery, "git": git_rev()})
    use_if_logged(run, "sft-gold:latest")  # lineage: v1 -> v2
    art = wandb.Artifact("sft-gold-v2", type="dataset", metadata={
        "rows": len(out), **stats, "source": "logistics_train.jsonl (same questions as sft-gold)",
        "changes": "alias variety (checked by execution) + failed-query recoveries; validation set unchanged"})
    art.add_file(str(DATA / "sft_gold_v2.jsonl"))
    run.log_artifact(art)
    run.finish()


if __name__ == "__main__":
    main()
