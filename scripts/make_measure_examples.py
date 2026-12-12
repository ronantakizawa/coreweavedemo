"""Targeted training examples for v3.1: the measure a question names decides the table, not the phrasing.

v3 answers 「2025年の不良数の合計はいくつですか？」 (factory test) by summing downtime minutes (停止記録.停止分) instead
of defects (生産実績.不良数), unanimously in every run, while every 不良数 question that names a plant is right. The
training database (logistics) mirrors the factory schema (出荷実績: 出荷数, 返品数 <-> 生産実績: 生産数, 不良数;
遅延記録.遅延分 <-> 停止記録.停止分), so the fix is taught there and never on the factory database, the test schema:

  - bare totals for every measure, in four calendar-year and two fiscal-year phrasings, so no phrasing goes with one
    table;
  - every other example first reads the schema of the table without the measure, then the one with it, so the model
    sees that the named column decides.

Every gold query is executed (non-empty result required); validation questions are skipped. Writes
data/sft_measure_v31.jsonl, and with --probe also data/factory_probe.jsonl: fresh test questions on the factory
database, in phrasings that appear neither in training nor in the factory test, to check that the fix generalizes
beyond the two diagnosed questions.

Where it sits: extend_mix.py adds the training examples (x5) to sft-mix-v3 as sft-mix-v3.1, the mix the reported
Qwen3.8-27B LoRA was trained on (train_sft_serverless.py); run_eval.py --split factory_probe evaluates the probe.
`make data` runs this script with --probe; nothing in it is random, so every run writes the same files.

Usage: python scripts/make_measure_examples.py [--probe]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ja_sql.agent import GLOSSARY, SYSTEM, TOOLS, _get_schema, _list_tables, db_path, execute_tool  # noqa: E402
from ja_sql.sqlcheck import nontrivial, run_sql  # noqa: E402

DATA = ROOT / "data"
SYS = SYSTEM + GLOSSARY  # with the glossary, like every example of the v3 mix
# measure -> (table, date column, the other dated table, which lacks this measure)
LOGISTICS = {"出荷数": ("出荷実績", "出荷日", "遅延記録"), "返品数": ("出荷実績", "出荷日", "遅延記録"),
             "遅延分": ("遅延記録", "発生日", "出荷実績")}
# measure -> (table, date column) on the factory database, for the probe
FACTORY = {"生産数": ("生産実績", "生産日"), "不良数": ("生産実績", "生産日"), "停止分": ("停止記録", "停止日")}
# "What is the total <measure> in <year>?" and variants: training phrasings (calendar year, fiscal year), then the
# probe's, which appear neither in training nor in the factory test
TRAIN_CAL = ["{y}年の{m}の合計はいくつですか？", "{y}年の{m}を合計してください。", "{y}年の{m}は合計でいくつ？",
             "{m}の{y}年の合計を教えてください。"]
TRAIN_FY = ["{y}年度の{m}の合計はいくつですか？", "{y}年度の{m}を合計してください。"]
PROBE_CAL = ["{y}年に記録された{m}をすべて足すといくつになりますか？", "{m}の合計値を{y}年の分だけ教えて。",
             "{y}年の1年間で{m}は合計いくつでしたか？"]
PROBE_FY = ["{y}年度の1年間で{m}は合計いくつでしたか？"]


def period(y: int, fiscal: bool) -> tuple[str, str]:
    """Fiscal year y (y年度): April 1 to March 31 of the next year. Calendar year: January 1 to December 31."""
    return (f"{y}-04-01", f"{y + 1}-03-31") if fiscal else (f"{y}-01-01", f"{y}-12-31")


def gold(table: str, col: str, date: str, lo: str, hi: str) -> str:
    """The gold query: the measure's total over the period, with day bounds (the style the 年度 guardrail reads)."""
    return f'SELECT SUM("{col}") FROM "{table}" WHERE "{date}" BETWEEN \'{lo}\' AND \'{hi}\''


def trajectory(question: str, sql: str, tables: list[str]) -> dict:
    """list_tables, get_schema for each table in order, run_sql, answer: tool outputs exactly as the agent sees them."""
    path = db_path("logistics")
    calls = [("list_tables", "{}")] + [("get_schema", json.dumps({"table": t}, ensure_ascii=False)) for t in tables]
    calls.append(("run_sql", json.dumps({"sql": sql}, ensure_ascii=False)))
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": question}]
    for i, (name, args) in enumerate(calls, start=1):
        text = (_list_tables(path) if name == "list_tables" else
                _get_schema(path, json.loads(args)["table"]) if name == "get_schema" else
                execute_tool(path, name, args)[0])
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": text})
    rows, _, err = run_sql(path, sql)
    assert err is None and nontrivial(rows), (question, err)  # every gold query runs and returns a value
    msgs.append({"role": "assistant", "content": f"結果は {rows[0][0]} です。\n\n```sql\n{sql}\n```"})
    return {"messages": msgs, "tools": TOOLS, "source": "measure", "db_id": "logistics"}


def train_examples() -> list[dict]:
    """Every training phrasing x measure x year on the logistics database (42 examples), skipping any question
    that is in the validation set."""
    # logistics_val chooses checkpoints, so none of its questions may become training data
    val = {json.loads(line)["question"] for line in open(DATA / "logistics_val.jsonl", encoding="utf-8")}
    out, n = [], 0
    for fiscal, phrasings, years in ((False, TRAIN_CAL, (2024, 2025)), (True, TRAIN_FY, (2023, 2024, 2025))):
        for tpl in phrasings:
            for m, (table, date, other) in LOGISTICS.items():
                for y in years:
                    q = tpl.format(y=y, m=m)
                    if q in val:
                        continue
                    sql = gold(table, m, date, *period(y, fiscal))
                    # every other example looks at the table without the measure first
                    out.append(trajectory(q, sql, [other, table] if n % 2 else [table]))
                    n += 1
    return out


def probe() -> list[dict]:
    """The 27 probe questions in run_eval.py's test format: every probe phrasing x measure x year, on the factory
    database, each gold query checked there."""
    path = db_path("factory")
    out = []
    for fiscal, phrasings, years in ((False, PROBE_CAL, (2024, 2025)), (True, PROBE_FY, (2023, 2024, 2025))):
        for tpl in phrasings:
            for m, (table, date) in FACTORY.items():
                for y in years:
                    sql = gold(table, m, date, *period(y, fiscal))
                    rows, _, err = run_sql(path, sql)
                    assert err is None and nontrivial(rows)
                    i = len(out)
                    out.append({"id": f"probe-{i:03d}", "db": "factory", "category": f"probe_{m}",
                                "key": f"probe|{m}|{y}|{'fy' if fiscal else 'cy'}|{i}", "question": tpl.format(y=y, m=m),
                                "gold_sql": sql, "ordered": False})
    return out


def main() -> None:
    """Write the training examples and, with --probe, the probe; with --log, version both as Artifacts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true", help="also write the factory probe test set")
    ap.add_argument("--log", action="store_true", help="log them as dataset Artifacts sft-measure-v31, factory-probe")
    args = ap.parse_args()
    tr = train_examples()
    (DATA / "sft_measure_v31.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in tr))
    print(len(tr), "training examples ->", DATA / "sft_measure_v31.jsonl")
    if args.probe:
        pr = probe()
        # The check is on the question text: a probe question can ask the same query as a factory test question
        # (9 of the 27 do), in a phrasing the test doesn't use. That is the point: the probe tests phrasing.
        test_qs = {json.loads(line)["question"] for line in open(DATA / "factory_eval.jsonl", encoding="utf-8")}
        assert not test_qs & {p["question"] for p in pr}, "probe question also in the factory test"
        (DATA / "factory_probe.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in pr))
        print(len(pr), "probe questions ->", DATA / "factory_probe.jsonl")
    if args.log:
        sys.path.insert(0, str(ROOT / "scripts"))
        import wandb
        from _common import ENTITY, PROJECT, use_if_logged
        run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-prep", name="measure-examples-v31")
        use_if_logged(run, "factory-eval:latest")  # the probe is checked against the factory test for overlap
        a = wandb.Artifact("sft-measure-v31", type="dataset", metadata={"examples": len(tr), "db": "logistics"},
                           description="v3.1 targeted examples: bare totals where the named measure decides the table")
        a.add_file(str(DATA / "sft_measure_v31.jsonl"))
        run.log_artifact(a)
        if args.probe:
            b = wandb.Artifact("factory-probe", type="dataset", metadata={"questions": len(pr)},
                               description="27 factory questions in phrasings used in neither training nor the factory test")
            b.add_file(str(DATA / "factory_probe.jsonl"))
            b.add_file(str(DATA / "factory.db"))  # the database the questions run on, so the Artifact stands alone
            run.log_artifact(b)
        run.finish()


if __name__ == "__main__":
    main()
