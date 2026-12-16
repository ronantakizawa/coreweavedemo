"""The W&B Report, the one the demo is presented from: the deck's story from the agenda to "Thank you!", in order,
then an appendix.

One section per slide, under the slide's title. Text is written out as short bullets. Every diagram and chart is
drawn by W&B itself: report_figures.py turns the logged results into shapes, this script logs them as tables to the
W&B run report-figures, and each panel draws one table with a custom-chart preset (a Vega-Lite spec). The training
section is the training run's own data: W&B draws its logged curves live from the run (CoreWeave Serverless SFT); one
row of its training data, as the model saw it (straight from the dataset Artifact), and the lineage links, which open
the live graph from the data to the run, the LoRA and its evaluations, are in the appendix. The report shows one
fine-tuned model and its one training run.

The text's numbers are written in, so check() first recomputes them from the logged results (results/,
results/lenient/, results/training_run.json) and refuses to publish if any differ; the charts are computed from the
same results. Every evaluation the report shows ran on W&B Inference (scripts/pipeline_coreweave.sh).

Publishing (main()), in order: check the numbers; fetch the training run's numbers into results/training_run.json;
download the training data Artifact for the row the report shows; check again, with the training run's numbers; stop
if the live report was edited in W&B since the last publish from here (stop_if_edited()); draw the figures; save the
custom-chart preset (or reuse it); log the figures and the report's tables to the report-figures run; wait until the
server's run summary has every table; save the report (wandb_workspaces.reports.v2). It needs WANDB_ENTITY in .env.
make report runs the dry run, and tests/test_report.py builds the blocks and runs check().

Usage:
  python scripts/build_deck_report.py --dry-run            # check the numbers, build the blocks; no W&B calls
  python scripts/build_deck_report.py --dry-run --dump F   # also write every figure's shapes to F for a preview
  python scripts/build_deck_report.py                      # fetch the training run, log the figures, publish
  python scripts/build_deck_report.py --figures-run ID     # the same, updating that figures run instead of a new one
  python scripts/build_deck_report.py --overwrite-live-edits  # publish over edits made in W&B's editor (look first)
  python scripts/build_deck_report.py --lang ja ...         # the Japanese report: the same, translated (report_i18n.py)
  python scripts/build_deck_report.py --lang ja --strings   # write the English texts to translate into report_ja.json
Preview a dump: report_figures.py --render F --out DIR (needs vl-convert-python; see report_figures.preview).
Publishing updates the project's report in place (same report ID).
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

from _common import ENTITY, PROJECT, RESULTS, ROOT, read_jsonl, require_entity

sys.path.insert(0, str(ROOT / "src"))  # the project's package, ja_sql (check() imports it)
import report_figures as F  # noqa: E402 - the figures, and the names of the run and results the report shows
import report_i18n as I  # noqa: E402 - the Japanese report's translations (report_ja.json)

# The report's identity: save() updates the report titled TITLE or one of OLD_TITLES (its earlier titles), so a rename
# keeps the same report and URL. WIDTH "fixed" is the fixed-width layout (not full width) that the figures' sizes and
# report_figures.TEXT_SCALE assume.
TITLE ="A Japanese analytics assistant that answers safely and runs cheaply"
OLD_TITLES = ("Japanese analytics assistant: benchmark experiments report",)
DESCRIPTION = "W&B Demo Project · Ronan Takizawa"
WIDTH = "fixed"
FORGE = "https://forge.coreweave.com"  # the CoreWeave Forge web app; its W&B pages are under /wandb
# The training run's saved workspace view (setup_workspaces.py makes it; nw= names the view)
VIEWS = {"training": f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql?nw=b1xa863acmf",
         "deploy": f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql?nw=v699ckl9v6u"}  # Demo 1 - Deploy decision
# The training data's lineage page. A report artifact block opens on its Overview tab whatever tab it's given, so the
# report links straight to the lineage tab instead.
LINEAGE = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/artifacts/dataset/sft-mix-v3.1/v0/lineage"
# The LoRA's lineage: the training data → the Serverless SFT run → the LoRA → the evaluation runs that loaded it
LORA_LINEAGE = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/artifacts/lora/ja-sql-qwen38-27b/v1/lineage"
# The training data's Files tab (every row) and the training run's page
DATA_FILES = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/artifacts/dataset/sft-mix-v3.1/v0/files"
TRAINING_URL = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/runs/ja-sql-qwen38-27b"
# English glosses of the Japanese in the training row the report shows (report_figures.training_example picks it):
# its question and the assistant's words. A newly picked row without a gloss stops the build (conversation_md())
GLOSS = {"2025年度の日用品の返品数は合計でいくつ？":
             "how many household goods were returned in fiscal 2025, April 2025 to March 2026?",
         "カテゴリ は c の列なので、z ではなく c で参照します。": "the category column is on c, so refer to it through c, not z",
         "結果は 2448 です。": "the result is 2,448",
         "データベースのテーブル名一覧を返す。": "the database's table names",
         "テーブルの CREATE 文とサンプル3行を返す。": "a table's CREATE statement and 3 sample rows",
         "読み取り専用で SQLite の SELECT を実行し、最大20行を返す。": "runs a read-only SELECT, up to 20 rows"}
CUT = 120  # the training row's tool results are cut at this many characters, with "…"
# The same row, quoted where Part 1 explains how fine-tuning learns: its question and its final query, shortened.
# blocks() checks both against the row when the dataset Artifact is downloaded.
EXAMPLE_Q = "2025年度の日用品の返品数は合計でいくつ？"
EXAMPLE_SQL = """SELECT SUM(z."返品数") … BETWEEN '2025-04-01' AND '2026-03-31'"""
# How an answer's SQL is matched with the gold SQL (src/ja_sql/sqlcheck.py), as a table in the figures run: one line
# per rule, each accepting more than the one before. check() tests each claim on small results.
SCORING_TABLE, SCORING_COLUMNS = "scoring_rules", ["Rule", "Accepts", "Used for"]
# What the factory database holds (data/factory.db, scripts/make_data.py), as a table in the figures run: one line per
# database table. check() recomputes the counts and the named values from the database.
FACTORY_TABLE, FACTORY_COLUMNS = "factory_data", ["Table", "What it records", "Key columns", "Rows"]
FACTORY_ROWS = [
    ["工場", "5 plants and where they are (東京第一工場 in Tokyo, 名古屋工場 in Aichi, …)", "工場名 / 所在地", "5"],
    ["製品", "8 products in 3 categories: electronic, resin and metal parts (電子部品, 樹脂部品, 金属部品)",
     "製品名 / 製品区分", "8"],
    ["設備", "20 machines, 4 in each plant: a press, an injection molder, an inspection unit and a transfer robot",
     "設備名 / 工場ID", "20"],
    ["生産実績", "units made and units defective, by plant, product and day", "生産日 / 生産数 / 不良数", "3,288"],
    ["停止記録", "every machine stop: the day, the minutes and the cause (設備故障, 材料不足, 品質異常, 段取り替え)",
     "停止日 / 停止分 / 原因", "665"],
]
# The report's two tables, drawn as figures (table_figures()): W&B's table panel showed "No rows to display", and the
# user asked for no report tables
TABLE_FIGURES = ("fig_factory_data", "fig_scoring_rules")
# Two factory test questions the slide quotes (check(): both are in data/factory_eval.jsonl)
FACTORY_EXAMPLES = ("2025年度上期の仙台工場の不良数の合計は？", "名古屋工場について、2024年度第2四半期の設備停止時間（分）を原因ごとに集計して。")
SNAPSHOT = ROOT / "report_outline.local.json"  # the report as last published from here (outline()), for stop_if_edited()
# The report's language (use_language()): "en" as written, or "ja", the Japanese report: a report of its own, built from
# the same blocks and figures with every text through TR (a report_i18n.Translator over report_ja.json)
LANG, TR = "en", None
# The Japanese report's own layout, from the user's edits in W&B's editor (report_ja.json): the English text of each
# block it leaves out, and the sections it shows collapsed under their heading. Empty for the English report.
OMIT, COLLAPSE = frozenset(), frozenset()
ENGLISH = (TITLE, OLD_TITLES, DESCRIPTION, SNAPSHOT)  # the English report's identity, which use_language("en") restores
# Shown in the training example's place before the dataset Artifact is downloaded (a fresh clone, CI); never published
NO_EXAMPLE = "*A row of the training data appears here when the dataset Artifact is downloaded (publishing does).*"
SCORING_RULES = [
    ["same_result", "same rows, same columns, same column order", "the building block of same_result_lenient"],
    ["same_result_lenient",
     "also columns in another order (up to 4 columns), and a names-only answer to a top-k question",
     'the score run_eval.py records on every test set ("strict" and "exact columns" in this report), and the vote: '
     "whether two samples agree (row order ignored)"],
    ["result_contains",
     "also extra columns, as long as some of the answer's columns reproduce the gold result exactly",
     'rescore_lenient.py\'s "answer contained" score ("lenient" in this report): Spider, BIRD with its '
     "flagged questions, manufacturing, and Claude Haiku 5.5 on the factory test"],
]
# The evaluations fig_compare shows, as Weave's comparison page links them: gpt-oss-120b (the baseline), the fine-tuned
# 27B and Claude Haiku 5.5, glossary on, run 1 (rescore_grounded.py prints the same IDs)
COMPARE_EVALS = {"factory": ("01a2664d-c198-74fb-803e-e0baec30fd23", "01a265be-5865-7c21-8a69-acc66fa1fcf7",
                             "01a26a30-68e4-718d-bf1a-16c55cbf2d63"),
                 "spider": ("01a26664-7b22-7ee3-8db6-667714799abd", "01a265f8-ebd4-717a-8edc-c53bd7b9113b",
                            "01a26a4f-3027-7c86-be6c-d7ad2c0c9a9e")}
# The signals on live traffic (setup_monitors.py) as a table in the figures run: each signal, and the two measures that
# need no judge, with how it's scored, when someone looks and why, and what the traffic of Dec 14 showed
# (signals_table(), from results/signals_check.json, which signals_check.py writes). Logged, not shown in the report.
SIGNALS_TABLE = "live_signals"
SIGNALS_COLUMNS = ["Signal", "Tracks", "Scored by", "Someone looks when", "Why that threshold", "Dec 14: 32 questions"]
SIGNALS_URL = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/weave/agents/signals"  # Weave's Agents view, Signals tab
# Tracing (Part 1): one question of the fine-tuned 27B's factory run 1 whose trace holds an SQL error and its fix
# (factory-0003: one sample named a column on the wrong table, then fixed it), and that whole evaluation, as Weave call
# pages; and the Agents view, where production turns are
TRACE_QUESTION = "factory-0003"
TRACE_URL = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/r/call/01a265be-5881-7ecb-bbc2-253bd1e288ad"
EVAL_URL = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/r/call/{COMPARE_EVALS['factory'][1]}"
AGENTS_URL = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/weave/agents"
REPO ="https://github.com/ronantakizawa/coreweavedemo"  # the code behind the report
# Result-name prefixes (report_figures): the fine-tuned 27B (S31: trained on sft-mix-v3.1), gpt-oss-120b, the base 27B.
# Run t of the factory test is results/<prefix>_t<t>.jsonl; another test set adds its name: <prefix>-<set>_t<t>.jsonl.
S31, BIG, BASE = F.FT_RUNS, F.BIG_RUNS, F.BASE_RUNS
# Lenient accuracy on the databases never seen in training (base 27B, fine-tuned 27B, gpt-oss), and the share right
# when the 3 samples agree there (fine-tuned 27B, gpt-oss): the numbers the text states
UNSEEN = {"manufacturing_ja": [41.1, 53.8, 50.7], "spider_dev_ja": [56.9, 76.0, 69.2], "bird_dev_ja": [46.2, 53.2, 51.6]}
UNSEEN_AGREED = [79.7, 77.7]
# Panel height for a figure: report panel grids use 32 px rows with 16 px gaps; a figure is drawn to fill an assumed
# ~1,000 px wide panel, plus ~44 px for the panel's title bar.
# ROW_PX is one grid row and its gap (32 + 16); chart() in blocks() turns a figure's size into rows.
PANEL_PX, CHROME_PX, ROW_PX = 1000, 44, 48


def conversation_md(ex: dict) -> str:
    """A training row (report_figures.training_example()) as markdown bullets, one a turn, in the order the model saw
    them: the tool definitions and the system prompt (the same in all 15,933 rows) summarized in English, then the
    question, every tool call and result, and the answer. A tool call is written name(argument), the SQL as it ran; a
    tool result is cut at CUT characters; the answer leaves out the SQL block that repeats its last query. Japanese text
    gets its English gloss from GLOSS: a line without one stops the build with a KeyError. The Japanese report (TR)
    translates the labels and needs no gloss."""
    def code(t: str) -> str:  # inline code on one line, cut at CUT characters
        t = " ".join(t.split())
        return f"`{t if len(t) <= CUT else t[:CUT].rstrip() + ' …'}`"

    def call(fn: dict) -> str:  # list_tables(), get_schema(出荷実績), run_sql(SELECT ...)
        args = json.loads(fn["arguments"] or "{}")
        return f"`{fn['name']}({', '.join(str(v) for v in args.values())})`"

    def said(t: str) -> str:  # Japanese text, then its gloss (none in the Japanese report)
        return t if TR else f"{t} ({GLOSS[t]})"

    # punctuation: Japanese uses full-width colons, commas and parentheses
    colon, comma, (op, cp) = ("：", "、", "（）") if TR else (":", ", ", (" (", ")"))
    tools = comma.join(f"{t['function']['name']}{op}{T(t['function']['description']) if TR else GLOSS[t['function']['description']]}{cp}"
                       for t in ex["tools"])
    out = [f"- **{T('Tools')}{colon}** {tools}",
           f"- **{T('System prompt')}{colon}** "
           + T("a data analyst answering in Japanese: check the real tables and columns with the tools and run the SQL "
               "before answering, then give the number and the SQL that produced it; and the business calendar's "
               "rules: 年度 runs April to March, its halves and quarters, Reiwa years, rates as decimals")]
    for m in ex["messages"]:
        role, text = m["role"], m.get("content") or ""
        if role == "system":
            continue  # summarized above
        if role == "user":
            out.append(f"- **{T('User')}{colon}** {said(text)}")
        elif role == "tool":
            out.append(f"- **{T('Tool result')}{colon}** {code(text)}")
        else:  # the assistant: its words (the answer without the SQL block it repeats), then its tool calls
            words = text.split("```")[0].strip()
            parts = ([said(words)] if words else []) + [call(tc["function"]) for tc in m.get("tool_calls") or []]
            out.append(f"- **{T('Assistant')}{colon}** {T(', then ').join(parts)}"
                       + (T(", and the SQL it ran") if "```" in text else ""))
    return "\n".join(out)


def check() -> None:
    """The numbers written into the text, recomputed from the logged results; exits if any differ.

    Each check is (what, the numbers the text states, the same numbers recomputed, tolerance). A number passes within
    its tolerance, usually half of the last digit the text shows (pct for one decimal, 0.005 for two), 0 for counts.
    So a change in the results can't leave the text stale: the build stops before anything is published."""
    from ja_sql.business import guard_effect, load_assumptions, summarize
    from ja_sql.stats import mcnemar_exact

    def rows(name: str) -> list[dict]:  # one evaluation's records, one per question (run_eval.py)
        return read_jsonl(RESULTS / f"{name}.jsonl")

    def acc(recs: list[dict]) -> float:  # execution accuracy, %: the share whose SQL returned the gold rows
        return 100 * sum(r["correct"] for r in recs) / len(recs)

    a = load_assumptions(ROOT / "business_assumptions.json")  # volume, analyst time and pay, the 1% wrong limit
    # Safe automation, %: answered automatically and right, at the confidence threshold summarize() picks for the 1%
    # wrong limit. guard "mismatch": the 年度 guardrail on; "off": confidence only.
    safe = lambda name, guard="mismatch": 100 * summarize(rows(name), a, guard=guard)["chosen"]["automation_rate"]  # noqa: E731
    pct = 0.05  # the text shows one decimal
    # The factory test (117 questions, 3 runs a model): accuracy and safe automation per run and their means; the
    # untrained 27B with thinking on (1 run); the fine-tuned 27B on the probe of 27 new phrasings
    checks = [("factory accuracy, fine-tuned 27B runs", [95.7, 97.4, 100.0], [acc(rows(f"{S31}_t{t}")) for t in range(3)],
               pct),
              ("factory accuracy, gpt-oss runs", [99.1, 98.3, 98.3], [acc(rows(f"{BIG}_t{t}")) for t in range(3)], pct),
              ("factory accuracy, means: fine-tuned 27B, gpt-oss, base 27B", [97.7, 98.6, 86.0],
               [sum(acc(rows(f"{m}_t{t}")) for t in range(3)) / 3 for m in (S31, BIG, BASE)], pct),
              ("factory accuracy, base 27B with thinking (1 run)", [81.2], [acc(rows(f"{F.THINK_RUNS}_t0"))], pct),
              ("probe accuracy, fine-tuned 27B runs", [100.0, 100.0, 100.0],
               [acc(rows(f"{S31}-factory_probe_t{t}")) for t in range(3)], pct),
              ("safe automation, fine-tuned 27B runs", [82.9, 81.2, 100.0], [safe(f"{S31}_t{t}") for t in range(3)], pct),
              ("safe automation, gpt-oss runs", [99.1, 98.3, 98.3], [safe(f"{BIG}_t{t}") for t in range(3)], pct),
              ("safe automation, base 27B runs", [0.0, 0.0, 0.0], [safe(f"{BASE}_t{t}") for t in range(3)], pct),
              ("safe automation, means: fine-tuned 27B, gpt-oss", [88.0, 98.6],
               [sum(safe(f"{m}_t{t}") for t in range(3)) / 3 for m in (S31, BIG)], pct)]
    # the deployed configuration (gpt-oss-120b + glossary + guardrail), over its 3 runs: wrong and escalated answers,
    # and the monthly saving
    deploy = [(summarize(rows(f"{BIG}_t{t}"), a, guard="mismatch"), len(rows(f"{BIG}_t{t}"))) for t in range(3)]
    checks += [("deploy, means: wrong %, escalated %", [0.3, 1.1],
                [sum(100 * s["chosen"][k] for s, _ in deploy) / 3 for k in ("wrong_rate", "escalation_rate")], pct),
               # counts over 3 × 117 answers: each run's rate × its questions, rounded back to whole answers
               ("deploy, of 351 answers: wrong, escalated", [1, 4],
                [sum(round(s["chosen"][k] * n) for s, n in deploy) for k in ("wrong_rate", "escalation_rate")], 0),
               ("deploy, monthly saving, ¥M (mean of runs)", [2.82],
                [sum(s["value"]["monthly_saving_yen"] for s, _ in deploy) / 3 / 1e6], 0.005)]

    # the guardrail: safe automation with it off and on (runs averaged), and the wrong answers it blocked in the runs
    # that meet the 1% limit
    def safe_mean(name: str, n: int, guard: str) -> float:  # safe automation averaged over the first n runs
        return sum(safe(f"{name}_t{t}", guard) for t in range(n)) / n

    def blocked(name: str, n: int) -> int:
        """Wrong answers the guardrail stopped (guard_effect's "prevented") among those confidence alone would send
        out at the run's threshold. Records keep the guardrail's verdict, so this is counted offline."""
        out = 0
        for t in range(n):
            recs = rows(f"{name}_t{t}")
            chosen = summarize(recs, a, guard="mismatch")["chosen"]
            if chosen["meets_target"]:  # a run that misses the limit has no threshold: it escalates everything
                out += guard_effect(recs, threshold=chosen["threshold"], guard="mismatch")["prevented"]
        return out
    # the first check's 6 numbers: each configuration with the guardrail off, then on
    checks += [("guardrail, safe automation off -> on: gpt-oss without the glossary, with it; fine-tuned 27B",
                [0.0, 47.9, 91.7, 98.6, 88.0, 88.0],
                [safe_mean(m, n, g) for m, n in ((F.BIG0_RUNS, 1), (BIG, 3), (S31, 3)) for g in ("off", "mismatch")],
                pct),
               ("guardrail, wrong answers blocked: gpt-oss without the glossary, with it; fine-tuned 27B", [2, 2, 0],
                [blocked(F.BIG0_RUNS, 1), blocked(BIG, 3), blocked(S31, 3)], 0)]

    # 2-of-3 majorities (exactly 2 samples agree): how often they were wrong, which decides whether a model can answer
    # on a majority within the 1% limit
    def majority(recs: list[dict]) -> list[dict]:
        """The answers 2 of 3 samples agreed on: with 3 samples the vote share is 0, 1/3, 2/3 or 1, and only 2/3 falls
        in [0.6, 1); the 1e-3 keeps a rounded 1.0 out."""
        return [r for r in recs if 0.6 <= r.get("confidence", 0.0) < 1 - 1e-3]
    maj = {m: [majority(rows(f"{m}_t{t}")) for t in range(3)] for m in (S31, BIG)}  # per model, per run
    checks.append(("2-of-3 majorities, wrong and all: gpt-oss over 3 runs; fine-tuned 27B in runs 1-2; its run 3 wrong",
                   [3, 57, 7, 39, 0],
                   [sum(not r["correct"] for x in maj[BIG] for r in x), sum(len(x) for x in maj[BIG]),
                    sum(not r["correct"] for x in maj[S31][:2] for r in x), sum(len(x) for x in maj[S31][:2]),
                    sum(not r["correct"] for r in maj[S31][2])], 0))
    # gpt-oss's wrong majorities with a mismatch verdict (the guardrail blocks those); how many are quarter questions
    caught = [r for x in maj[BIG] for r in x if not r["correct"] and r.get("guard_verdict") == "mismatch"]
    checks.append(("gpt-oss's wrong 2-of-3 majorities the guardrail blocked; of them, quarter questions", [2, 2],
                   [len(caught), sum(r["category"] == "quarter" for r in caught)], 0))
    unseen_p, ahead = {}, {}  # the fine-tuned 27B against gpt-oss and the base 27B: paired lenient p, points ahead
    for split, want in UNSEEN.items():
        # question id → right, per model, from the lenient re-scores (rescore_lenient.py); one run each
        ok = {m: {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{m}-{split}_t0.jsonl")}
              for m in (BASE, S31, BIG)}
        got = {m: 100 * sum(ok[m].values()) / len(ok[m]) for m in (BASE, S31, BIG)}
        checks.append((f"lenient {split}: base 27B, fine-tuned 27B, gpt-oss", want, [got[m] for m in (BASE, S31, BIG)],
                       pct))
        ids = sorted(ok[S31])  # pairs the models question by question for McNemar's test
        unseen_p[split] = [mcnemar_exact([ok[o][i] for i in ids], [ok[S31][i] for i in ids])["p_value"]
                           for o in (BIG, BASE)]
        ahead[split] = [got[S31] - got[o] for o in (BIG, BASE)]
    # BIRD dev's 43 flagged translations, scored on their own (lenient): how many, each model's accuracy, the paired p
    flagged = {m: {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{m}-bird_dev_ja_flagged_t0.jsonl")}
               for m in (BASE, S31, BIG)}
    ids = sorted(flagged[S31])
    checks += [("flagged BIRD dev: questions; lenient base 27B, fine-tuned 27B, gpt-oss", [43, 44.2, 27.9, 32.6],
                [len(ids)] + [100 * sum(flagged[m].values()) / len(flagged[m]) for m in (BASE, S31, BIG)], pct),
               ("flagged BIRD dev, paired p: fine-tuned 27B vs gpt-oss", [0.77],
                [mcnemar_exact([flagged[BIG][i] for i in ids], [flagged[S31][i] for i in ids])["p_value"]], 0.005)]
    # BIRD dev's formula_1 database is also in Spider's training data: how many questions it holds, and BIRD dev's
    # result without them (the text says the result holds)
    bird_db = {r["id"]: str(r.get("db")) for r in read_jsonl(ROOT / "data" / "bird_dev_ja.jsonl")}
    bird = {m: {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{m}-bird_dev_ja_t0.jsonl")}
            for m in (BASE, S31, BIG)}
    f1 = {i for i in bird[S31] if "formula_1" in bird_db[i]}
    rest = sorted(set(bird[S31]) - f1)
    rest_acc = {m: 100 * sum(bird[m][i] for i in rest) / len(rest) for m in bird}
    rest_p = {o: mcnemar_exact([bird[o][i] for i in rest], [bird[S31][i] for i in rest])["p_value"] for o in (BIG, BASE)}
    checks += [("BIRD dev questions on formula_1 (also in Spider's training data), of all", [170, 1480],
                [len(f1), len(bird[S31])], 0),
               ("BIRD dev without formula_1, points the fine-tuned 27B is ahead: of gpt-oss, of the base 27B", [1.5, 7.6],
                [rest_acc[S31] - rest_acc[BIG], rest_acc[S31] - rest_acc[BASE]], pct),
               ("BIRD dev without formula_1, paired p vs gpt-oss", [0.34], [rest_p[BIG]], 0.005),
               ("BIRD dev without formula_1, paired p vs the base 27B: below 0.0001", [0], [rest_p[BASE]], 0.0001)]
    mix_file = ROOT / "artifacts" / f"{F.TRAINING_DATA}:v0" / "sft_mix_v31.jsonl"
    if mix_file.exists():  # the dataset Artifact's local copy, downloaded when publishing
        checks.append(("training examples on formula_1 (Spider)", [64],
                       [sum((r.get("db") or r.get("db_id")) == "formula_1" for r in read_jsonl(mix_file))], 0))
    # strict scores: results/ keeps run_eval.py's own scoring; results/lenient/ holds the re-scored copies
    strict = {m: acc(rows(f"{m}-manufacturing_ja_t0")) for m in (BIG, S31)}
    checks += [("unseen, points the fine-tuned 27B is ahead of gpt-oss: manufacturing, Spider dev, BIRD dev",
                [3.0, 6.8, 1.6], [ahead[s][0] for s in UNSEEN], pct),
               ("unseen, points the fine-tuned 27B is ahead of the base 27B: manufacturing, Spider dev, BIRD dev",
                [12.7, 19.2, 7.0], [ahead[s][1] for s in UNSEEN], pct),
               ("strict manufacturing: gpt-oss, fine-tuned 27B", [30.4, 52.9], [strict[BIG], strict[S31]], pct),
               ("unseen, paired p, fine-tuned 27B vs gpt-oss: manufacturing, BIRD dev", [0.20, 0.29],
                [unseen_p[s][0] for s in ("manufacturing_ja", "bird_dev_ja")], 0.005),
               # "p < 0.0001" in the text: 0 with tolerance 0.0001, so p must be at most 0.0001
               ("unseen, paired p, fine-tuned 27B vs gpt-oss: Spider dev, below 0.0001", [0],
                [unseen_p["spider_dev_ja"][0]], 0.0001),
               ("unseen, paired p, fine-tuned 27B vs base 27B: all below 0.0001", [0, 0, 0],
                [unseen_p[s][1] for s in UNSEEN], 0.0001)]
    # The factory runs pooled: both models' answers paired by run and question (both in gpt-oss's question order), so
    # McNemar's test counts the questions only one of them got right
    big, small = [], []
    for t in range(3):
        b = {r["id"]: r["correct"] for r in rows(f"{BIG}_t{t}")}
        s = {r["id"]: r["correct"] for r in rows(f"{S31}_t{t}")}
        big += [b[i] for i in sorted(b)]
        small += [s[i] for i in sorted(b)]
    m = mcnemar_exact(big, small)  # a = gpt-oss, b = the fine-tuned 27B; only_b: questions only the 27B got right
    checks.append(("factory, runs pooled: only the fine-tuned 27B right, only gpt-oss right; p", [5, 8, 0.58],
                   [m["only_b"], m["only_a"], m["p_value"]], 0.005))
    # AI cost per question, $: each record's cost_usd (its 3 samples' tokens × list price), averaged over the 3 runs
    cost = {k: sum(r["cost_usd"] for t in range(3) for r in rows(f"{k}_t{t}")) / (3 * len(rows(f"{k}_t0")))
            for k in (BIG, S31)}
    checks += [("AI cost per question, $: gpt-oss, fine-tuned 27B", [0.00082, 0.0081], [cost[BIG], cost[S31]], 0.00005),
               ("AI cost per question: the fine-tuned 27B's multiple of gpt-oss", [10], [cost[S31] / cost[BIG]], 0.5),
               ("AI cost a month with gpt-oss, $", [0.82], [cost[BIG] * a["questions_per_month"]], 0.005)]
    # the overview's summary in words: "98 of every 100" questions answered on their own (safe automation, rounded
    # down), "about ¥2.8M" saved a month, 1,000 questions a month at 30 minutes each, and the AI "under ¥200 a month"
    # (gpt-oss at the assumed exchange rate)
    checks += [("overview: of every 100 questions, answered on their own (rounded down); ¥M saved a month", [98, 2.8],
                [math.floor(sum(safe(f"{BIG}_t{t}") for t in range(3)) / 3),
                 sum(s["value"]["monthly_saving_yen"] for s, _ in deploy) / 3 / 1e6], 0.05),
               ("overview: questions a month, analyst minutes a question; the AI under ¥200 a month", [1000, 30, 1],
                [a["questions_per_month"], a["analyst_minutes_per_question"],
                 cost[BIG] * a["questions_per_month"] * a["yen_per_usd"] < 200], 0)]
    # every evaluation on W&B Inference (the open models): questions answered (3 samples each) and their cost
    files = ([f"{m}_t{t}" for m in (S31, BIG, BASE) for t in range(3)] + [f"{F.BIG0_RUNS}_t0", f"{F.THINK_RUNS}_t0"]
             + [f"{S31}-factory_probe_t{t}" for t in range(3)]
             + [f"{m}-{s}_t0" for m in (S31, BIG, BASE) for s in (*UNSEEN, "bird_dev_ja_flagged")])
    evals = [r for f in files for r in rows(f)]
    checks.append(("the evaluations on W&B Inference: questions answered, $ at list prices", [10560, 87.54],
                   [len(evals), sum(r["cost_usd"] for r in evals)], 0.005))
    # the case for the fine-tuned 27B (its own section): exact-format accuracy on two more databases, speed, tokens,
    # gpt-oss's empty replies, and W&B Inference's price per token
    from ja_sql.models import load_prices, price_for
    listed = load_prices()
    wb = {m: price_for(i, listed) for m, i in ((S31, "Qwen/Qwen3.8-27B"), (BIG, "openai/gpt-oss-120b"))}
    fac = {m: [r for t in range(3) for r in rows(f"{m}_t{t}")] for m in (S31, BIG)}
    tok = {m: [sum(r[k] for r in fac[m]) / len(fac[m]) for k in ("input_tokens", "output_tokens")] for m in (S31, BIG)}
    med = {m: statistics.median(r["latency_s"] for r in fac[m]) for m in (S31, BIG)}
    checks += [("case: strict Spider dev, BIRD dev: fine-tuned 27B, gpt-oss", [75.5, 54.2, 52.7, 36.6],
                [acc(rows(f"{m}-{s}_t0")) for s in ("spider_dev_ja", "bird_dev_ja") for m in (S31, BIG)], pct),
               ("case: median seconds a factory question: fine-tuned 27B, gpt-oss", [4.1, 7.9], [med[S31], med[BIG]],
                pct),
               ("case: output tokens a factory question, thousands: fine-tuned 27B, gpt-oss", [0.9, 2.0],
                [tok[S31][1] / 1e3, tok[BIG][1] / 1e3], pct),
               ("case: gpt-oss empty replies a factory question", [1.5],
                [sum(r.get("empty_replies", 0) for r in fac[BIG]) / len(fac[BIG])], pct),
               ("case: % fewer tokens a question than gpt-oss, read and written", [14, 56],
                [100 * (1 - tok[S31][i] / tok[BIG][i]) for i in (0, 1)], 0.5),
               ("case: W&B Inference's price per token, Qwen3.8-27B over gpt-oss, input and output", [13, 18],
                [wb[S31][i] / wb[BIG][i] for i in (0, 1)], 0.5)]
    # the two models on their own GPUs (prices_gpu.json, its own section): a month of the cheapest CoreWeave GPU each
    # fits on, the cheapest card on sale in Japan, the weights that decide the GPU, a month of W&B Inference to compare
    g = json.loads((ROOT / "prices_gpu.json").read_text())
    cw, jp, on, wt, hours = g["coreweave"], g["onprem_jpy"], g["runs_on"], g["weights_gb"], g["hours_per_month"]
    us = g["onprem_usd_street"]
    moe, dense = g["params_b"]["openai/gpt-oss-120b"], g["params_b"]["Qwen/Qwen3.8-27B"]
    month = {k: cw[on[k]["coreweave"]] * hours for k in ("v31", "big")}
    card = {k: jp[on[k]["onprem"]] for k in ("v31", "big")}
    q = a["questions_per_month"]
    checks += [("GPU: one CoreWeave GPU all month, $: fine-tuned 27B (L40), gpt-oss (A100)", [1935, 3095],
                [month["v31"], month["big"]], 0.5),
               ("GPU: CoreWeave's price an hour, $: L40, A100", [2.65, 4.24],
                [cw[on["v31"]["coreweave"]], cw[on["big"]["coreweave"]]], 0.005),
               ("GPU: the card on-prem, ¥: RTX PRO 5000 48 GB, RTX PRO 6000 Max-Q", [1388000, 2498000],
                [card["v31"], card["big"]], 0.5),
               ("GPU: the fine-tuned 27B cheaper by: CoreWeave, the card on-prem, the 72 GB card for gpt-oss",
                [1.6, 1.8, 1.3], [month["big"] / month["v31"], card["big"] / card["v31"],
                                  jp["RTX PRO 5000 Blackwell 72 GB"] / card["v31"]], 0.05),
               ("GPU: cards on sale in Japan, ¥M: RTX PRO 5000 48 GB, RTX PRO 6000 Max-Q, DGX Spark, RTX PRO 5000 72 GB",
                [1.39, 2.50, 1.55, 1.80], [jp[n] / 1e6 for n in ("RTX PRO 5000 Blackwell 48 GB",
                                                                  "RTX PRO 6000 Blackwell Max-Q 96 GB", "DGX Spark 128 GB",
                                                                  "RTX PRO 5000 Blackwell 72 GB")], 0.005),
               ("GPU: US street prices, the card for gpt-oss over the 27B's, low and high", [1.8, 2.5],
                [min(us[on["big"]["onprem"]]) / max(us[on["v31"]["onprem"]]),
                 max(us[on["big"]["onprem"]]) / min(us[on["v31"]["onprem"]])], 0.05),
               ("GPU: weights, GB: the 27B in 8 bits, in 16 bits; gpt-oss-120b", [31, 56, 65],
                [wt["Qwen/Qwen3.8-27B-FP8"], wt["Qwen/Qwen3.8-27B"], wt["openai/gpt-oss-120b"]], 0.5),
               # why gpt-oss-120b costs less (the AI cost slide): a mixture of experts, 4 of 128 experts a layer for each
               # token, 5.1B of its 117B parameters, against the dense 27B's 27B; W&B Inference's price per token
               ("MoE: gpt-oss-120b's parameters (B), active a token (B), experts a layer, active a token; the dense "
                "27B's (B); a token's compute against the 27B's", [117, 5.1, 128, 4, 27, 0.2],
                [moe["total"], moe["active"], moe["experts_per_layer"], moe["experts_per_token"], dense["active"],
                 moe["active"] / dense["active"]], 0.02),
               ("MoE: W&B Inference per token, Qwen3.8-27B over gpt-oss-120b: input, output", [13, 18],
                [listed["Qwen/Qwen3.8-27B"][i] / listed["openai/gpt-oss-120b"][i] for i in (0, 1)], 0.5),
               ("GPU: W&B Inference a month at this volume, $: fine-tuned 27B, gpt-oss", [8.12, 0.82],
                [cost[S31] * q, cost[BIG] * q], 0.005),
               ("GPU: minutes between questions at this volume; the RTX PRO 6000 over its launch price, % more", [44, 87],
                [hours * 60 / q, 100 * (g["rtx_pro_6000_list_usd"]["now"] / g["rtx_pro_6000_list_usd"]["launch"] - 1)],
                0.5)]
    run_file = RESULTS / "training_run.json"  # written when publishing (report_figures.training_run)
    if run_file.exists():
        run = json.loads(run_file.read_text())
        checks.append(("training run: steps, LoRA rank, minutes training, minutes from submission to the first step",
                       [3984, 8, 103, 90], [run["steps"], run["lora_r"], round(run["wall_s"] / 60),
                                            round(run["to_first_step_s"] / 60)], 0))
        # the training time only, not the time in the queue; 0.05, since the text says "about $4.60"
        checks.append(("training at the Serverless SFT list price ($2.70 per active GPU-hour), $", [4.60],
                       [2.70 * run["wall_s"] / 3600], 0.05))
        # the settings the run's config records (a training_run.json written before they were saved fails: -1)
        cfg = run.get("config", {})
        checks.append(("training settings (the run's config): peak learning rate, batch, epochs; cosine schedule",
                       [0.0002, 4, 1, 1], [cfg.get("peak_lr", -1), cfg.get("batch_size", -1), cfg.get("epochs", -1),
                                           cfg.get("schedule") == "cosine"], 0))
        # the overview's "under $100": the training job and every open-model evaluation, at list prices
        checks.append(("overview: the training job and the evaluations, under $100", [1],
                       [2.70 * run["wall_s"] / 3600 + sum(r["cost_usd"] for r in evals) < 100], 0))
        # how fine-tuning learns (Part 1): the tokens the loss is computed on (the assistant's) and all the tokens,
        # about 1 in 5; the loss at the start and the end; -log p for the illustrated guesses (90%, 5% and 60% sure);
        # the learning rate's warm-up (share of steps, the step it peaks at), peak and last value; 3,984 steps of 4
        # conversations go once through the 15,933 examples (the training data group below checks that count)
        lr = run.get("lr", {})
        checks += [("fine-tuning: tokens scored, all tokens (millions); all per scored", [4.5, 23.6, 5],
                    [run["loss_tokens"] / 1e6, run["tokens"] / 1e6, round(run["tokens"] / run["loss_tokens"])], 0.05),
                   ("fine-tuning: loss at the start, at the end", [0.244, 0.014], [run["loss_start"], run["loss_end"]],
                    0.0005),
                   ("fine-tuning: -log p at 90%, 5% and 60% sure", [0.1, 3.0, 0.5],
                    [-math.log(x) for x in (0.9, 0.05, 0.6)], 0.05),
                   ("fine-tuning, learning rate: warm-up % of steps, the step it peaks at, peak, last",
                    [10, 398, 0.0002, 0], [100 * cfg.get("warmup_ratio", -1), lr.get("peak_step", -1),
                                           lr.get("peak", -1), lr.get("last", -1)], 0),
                   ("fine-tuning: steps of 4 conversations, once through the 15,933 examples", [1],
                    [math.ceil(15933 / cfg.get("batch_size", 1)) == run["steps"]], 0)]
        # the guide to the training charts: each chart's mean over the run (training_run()'s "mean"; the gradient
        # norm on every step); the tiles' medians it names (tokens/s, GPU %); the highest step's memory in GiB (the
        # tile) and GB (the chart's axis is in bytes); the warm-up's "about 400" steps
        m = run.get("mean", {})
        checks += [("training charts, means: loss", [0.021], [m.get("loss", -1)], 0.0005),
                   ("training charts, means: learning rate (x 1e-4), gradient norm; the steps with a norm",
                    [1.0, 0.20, 3984], [m.get("lr", -1) / 1e-4, m.get("grad_norm", -1), m.get("grad_steps", -1)], 0.005),
                   ("training charts, means: tokens/s, peak memory (GB), GPU utilization (%)", [4015, 59, 92],
                    [m.get("tokens_s", -1), m.get("peak_mem_bytes", -1) / 1e9, m.get("gpu_util", -1)], 0.5),
                   ("training charts: the tiles' medians (tokens/s, GPU %); the highest step's memory, GiB and GB; "
                    "the warm-up's steps", [4050, 100, 60.0, 64, 400],
                    [run["tokens_s"], run.get("gpu_util", -1), run["peak_mem_gib"], run["peak_mem_gib"] * 2**30 / 1e9,
                     lr.get("peak_step", -1)], 2)]
        # the tensor-core chart's guide: its mean; the job's pauses (steps logged more than 10 s after the one before,
        # [step, seconds]) come every 500 steps, the first right after step 500, and last about 12 s
        pauses = run.get("pauses", [])
        every = {b[0] - a[0] for a, b in zip(pauses, pauses[1:])}
        checks += [("training charts, tensor cores active: mean %; the pauses: every N steps, about S seconds",
                    [47, 500, 12], [m.get("tensor_active", -1),
                                    every.pop() if len(every) == 1 and pauses[0][0] - 1 == pauses[1][0] - pauses[0][0]
                                    else -1, statistics.mean(p[1] for p in pauses) if pauses else -1], 0.5)]

    # The last group: the 3-sample vote (how often agreed and split answers are wrong), the glossary, the cost of an
    # escalation and the training data's make-up
    # all 3 samples returned the same rows, with SQL: the agreement half of decide()'s condition to answer (decide()
    # also needs the run finished and the 年度 guardrail passed)
    def agreed(r: dict) -> bool:
        return r.get("confidence", 0.0) >= 1 - 1e-3 and bool(r.get("sql"))

    def acc_where(recs: list[dict], keep) -> float:  # accuracy among the records keep() selects
        return acc([r for r in recs if keep(r)])

    factory = {m: [r for t in range(3) for r in rows(f"{m}_t{t}")] for m in (S31, BIG)}  # 3 runs pooled: 351 a model
    unseen = {m: [r for s in ("manufacturing_ja", "spider_dev_ja", "bird_dev_ja")  # the 3 unseen databases, pooled
                  for r in read_jsonl(RESULTS / "lenient" / f"{m}-{s}_t0.jsonl")] for m in (S31, BIG)}
    no_g, with_g = rows(f"{F.BIG0_RUNS}_t0"), rows(f"{BIG}_t0")  # gpt-oss's first run without and with the glossary

    def by_cat(recs: list[dict], category: str) -> float:  # accuracy on one question category
        return acc([r for r in recs if r["category"] == category])

    mix = json.loads((RESULTS / "mix_v3_stats.json").read_text())  # the training mix's counts (build_mix.py)
    # the targeted examples (make_measure_examples.py); the mix holds each 5 times
    targeted = len(read_jsonl(ROOT / "data" / "sft_measure_v31.jsonl"))
    minutes = a["analyst_minutes_per_question"]
    checks += [("factory, wrong when the samples agree / split: fine-tuned 27B, gpt-oss", [0.3, 12.1, 0.0, 8.3],
                [100 - acc_where(factory[m], f) for m in (S31, BIG) for f in (agreed, lambda r: not agreed(r))], pct),
               ("unseen databases, right when the samples agree: fine-tuned 27B, gpt-oss", UNSEEN_AGREED,
                [acc_where(unseen[m], agreed) for m in (S31, BIG)], pct),
               ("factory, answers where the samples disagree, of 351: fine-tuned 27B, gpt-oss", [58, 60],
                [sum(not agreed(r) for r in factory[m]) for m in (S31, BIG)], 0),
               # 0.5: the text gives these as whole percentages
               ("glossary, gpt-oss: 年度 and 四半期 right without it, 年度 with it", [57, 75, 100],
                [by_cat(no_g, "fiscal_year"), by_cat(no_g, "quarter"), by_cat(with_g, "fiscal_year")], 0.5),
               ("glossary, gpt-oss: accuracy without, with", [82.1, 99.1], [acc(no_g), acc(with_g)], pct),
               ("an escalation: analyst minutes, yen", [30, 3000], [minutes, minutes / 60 * a["analyst_yen_per_hour"]],
                0),
               ("training data: Spider, BIRD, calendar, targeted × 5, total", [6997, 7896, 830, 210, 15933],
                [mix["spider/kept"], mix["bird/kept"], mix["calendar/kept"], 5 * targeted,
                 mix["train_examples"] + 5 * targeted], 0)]
    # Part 2, comparing evaluations in Weave: the accuracies and fig_compare's measures, run 1 of each on
    # the factory test and Spider dev; grounded re-scored with the date fix (results/grounded/, rescore_grounded.py)
    sp = "-spider_dev_ja"

    def run1(m: str, test: str = "") -> list[dict]:
        return rows(f"{m}{test}_t0")

    def regrounded(m: str, test: str = "") -> list[dict]:
        return read_jsonl(RESULTS / "grounded" / f"{m}{test}_t0.jsonl")

    def share(recs: list[dict], key: str) -> float:  # %
        return 100 * statistics.mean(r[key] for r in recs)

    def per_q(m: str, test: str, f) -> float:  # a question's mean, run 1
        return statistics.mean(f(r) for r in run1(m, test))

    def contained(m: str) -> float:  # Spider dev, answer contained (rescore_lenient.py)
        return acc(read_jsonl(RESULTS / "lenient" / f"{m}{sp}_t0.jsonl"))

    tokens = lambda r: r["input_tokens"] + r["output_tokens"]  # noqa: E731 - input and output, 3 samples
    checks += [("compare, accuracy: gpt-oss without the glossary (factory), the fine-tuned 27B on BIRD dev's "
                "flagged questions; then both on the factory test", [82.1, 27.9, 99.1, 95.7],
                [acc(run1(F.BIG0_RUNS)), acc(run1(S31, "-bird_dev_ja_flagged")), acc(run1(BIG)), acc(run1(S31))], pct),
               ("compare, Spider dev: exact columns, fine-tuned 27B, gpt-oss, the gap; the gap, answer contained",
                [75.5, 54.2, 21.3, 6.8],
                [acc(run1(S31, sp)), acc(run1(BIG, sp)), acc(run1(S31, sp)) - acc(run1(BIG, sp)),
                 contained(S31) - contained(BIG)], pct),
               ("compare, grounded re-scored: factory fine-tuned 27B, gpt-oss; Spider dev, the same; gpt-oss "
                "factory as logged", [100.0, 98.3, 87.3, 84.3, 42.7],
                [share(regrounded(S31), "grounded"), share(regrounded(BIG), "grounded"),
                 share(regrounded(S31, sp), "grounded"), share(regrounded(BIG, sp), "grounded"),
                 share(run1(BIG), "grounded")], pct),
               ("compare, gpt-oss factory answers still flagged after the re-score", [2],
                [sum(not r["grounded"] for r in regrounded(BIG))], 0),
               ("compare, factory tokens a question, thousands: fine-tuned 27B, gpt-oss", [14.4, 17.8],
                [per_q(S31, "", tokens) / 1000, per_q(BIG, "", tokens) / 1000], pct),
               ("compare, factory: gpt-oss's extra tokens a question, %", [24],
                [100 * (per_q(BIG, "", tokens) / per_q(S31, "", tokens) - 1)], 0.5),
               ("compare, factory seconds a question: fine-tuned 27B, gpt-oss", [4.5, 9.9],
                [per_q(S31, "", lambda r: r["latency_s"]), per_q(BIG, "", lambda r: r["latency_s"])], pct)]
    # Appendix: the agent's three tools, as defined (their names, run_sql's guard, the limits the tool descriptions
    # give the model), and where the data comes from (report_figures.data_sources, which fig_data_sources draws)
    from ja_sql.agent import TOOLS
    from ja_sql.sqlcheck import MAX_ROWS, TIMEOUT_S
    desc = {t["function"]["name"]: t["function"]["description"] for t in TOOLS}
    ds = F.data_sources()
    train_total = sum(n for _, n, _, _ in ds["train"])
    synthetic = sum(n for _, n, origin, _ in ds["train"] if origin == "ours")  # generated by our code
    checks += [("appendix, tools: the three by name; run_sql's limit (s), rows counted; 20 rows, 3 sample rows "
                "(the descriptions: 最大20行, サンプル3行)", [1, 10, 200, 1, 1],
                [list(desc) == ["list_tables", "get_schema", "run_sql"], TIMEOUT_S, MAX_ROWS,
                 "最大20行" in desc["run_sql"], "サンプル3行" in desc["get_schema"]], 0),
               ("appendix, data: calendar, targeted (each × 5), synthetic examples, training total, factory questions",
                [166, 42, 1040, 15933, 117],
                [ds["calendar"], ds["targeted"], synthetic, train_total, len(rows(f"{S31}_t0"))], 0),
               ("appendix, data: test sets: Spider dev, BIRD dev, manufacturing, flagged", [981, 1480, 560, 43],
                [ds["sizes"][s] for s in ("spider_dev_ja", "bird_dev_ja", "manufacturing_ja", "bird_dev_ja_flagged")],
                0),
               ("appendix, data: synthetic share of the training examples, %", [6.5], [100 * synthetic / train_total],
                pct)]
    # Appendix: the scoring rules (SCORING_RULES): what each rule accepts, tried on small results, and who uses which
    import rescore_lenient
    import rescore_stated
    from ja_sql import agent, scorers
    from ja_sql.sqlcheck import result_contains, results_agree, same_result, same_result_lenient
    gold, swapped, extra = [(1, "a"), (2, "b")], [("a", 1), ("b", 2)], [(1, "a", 9), (2, "b", 9)]
    four, five = [(0, 1, 2, 3)], [(0, 1, 2, 3, 4)]  # one row each, compared with its columns reversed
    top, names = [("x", 10), ("y", 7)], [("x",), ("y",)]  # a top-k result (names, then totals), and the names alone
    checks += [("appendix, scoring: same_result, swapped columns; lenient: swapped columns, 4 wide, 5 wide; names only, "
                "top-k, other; extra columns; result_contains: extra columns", [0, 1, 1, 0, 1, 0, 0, 1],
                [same_result(gold, swapped, False), same_result_lenient(gold, swapped, False),
                 same_result_lenient(four, [r[::-1] for r in four], False),
                 same_result_lenient(five, [r[::-1] for r in five], False),
                 same_result_lenient(top, names, True, "topk"), same_result_lenient(top, names, True),
                 same_result_lenient(gold, extra, False), result_contains(gold, extra, False)], 0),
               ("appendix, scoring, used by: run_eval's scorer; the vote, rows and columns in any order; "
                "rescore_lenient; rescore_stated", [1, 1, 1, 1, 1],
                [scorers.same_result_lenient is same_result_lenient, agent.results_agree is results_agree,
                 results_agree(gold, swapped[::-1]), rescore_lenient.contains is result_contains,
                 rescore_stated.result_contains is result_contains], 0)]
    # Part 2, signals on live traffic (signals_table()): the 32 traffic questions of Dec 14 and the 4 of the smoke run
    # before them, against the truth (signals_check.py); the judge's calibration (also on the design-decisions slides)
    sig = json.loads((RESULTS / "signals_check.json").read_text())
    smoke = json.loads((RESULTS / "signals_check_smoke.json").read_text())
    run, dep = sig["as_run"], sig["deployed"]  # as the traffic ran (all 3 samples agree), and 2-of-3 replayed
    zeros = [t for t in smoke["turns_detail"] if t["planted"] and not t["escalated"]]  # planted, answered anyway
    cal = judge_calibration()
    checks += [("signals: questions, planted; turns with all 3 verdicts; smoke-run questions", [32, 2, 32, 4],
                [sig["turns"], sig["planted"], sig["turns_with_all_verdicts"], smoke["turns"]], 0),
               ("signals, as run (all 3 agree): traffic questions handed off, of; its gate, the factory test's rate, %",
                [9, 30, 30.8, 17.1], [run["real_escalated"], run["real"], 100 * run["gate"], 100 * run["test_rate"]],
                pct),
               ("signals, 2-of-3 replayed: traffic questions handed off; extra hand-offs with the right answer, of",
                [1, 8, 8], [dep["real_escalated"], *sig["majority_right_when_escalated"]], 0),
               ("signals: planted questions handed off; answers judged, flagged likely-wrong, wrong", [2, 21, 0, 0],
                [run["planted_escalated"], sig["likely_wrong"]["answered"], sig["likely_wrong"]["flagged"],
                 run["answered_wrong"]], 0),
               ("signals smoke run: planted questions answered; with all 3 samples agreeing; flagged by any judge; "
                "response-quality", [1, 1, 0, 1.0],
                [len(zeros), sum(t["confidence"] >= 1 - 1e-3 for t in zeros),
                 sum(bool(t["likely_wrong"]) or bool(t["monitor_likely_wrong"]) for t in zeros),
                 statistics.mean(t["quality"] for t in zeros) if zeros else -1], 0.05),
               ("judge calibration: answers, right, false alarms, wrong, caught", [351, 329, 0, 22, 4],
                [cal["answers"], cal["right"], cal["false_alarms"], cal["wrong"], cal["caught"]], 0),
               ("assumptions: a wrong answer, yen; the limit, %; yen a month per 1% handed off", [50000, 1, 30000],
                [a["cost_per_wrong_answer_yen"], 100 * a["max_wrong_rate"],
                 0.01 * a["questions_per_month"] * minutes / 60 * a["analyst_yen_per_hour"]], 0)]
    # Part 1, tracing: the fine-tuned 27B's factory run 1, whose Weave trace the slide links. Its records count what the
    # trace holds: a model call per step plus each empty-reply retry (openai.chat.completions.create), a tool call
    # per execute_tool; and the linked question (TRACE_QUESTION) hit one tool error and still ended right, all 3 agreeing
    traced = rows(f"{S31}_t0")
    linked = next(r for r in traced if r["id"] == TRACE_QUESTION)
    checks += [("tracing, the fine-tuned 27B's factory run 1: questions, model calls, tool calls, tool errors, API "
                "errors", [117, 1777, 1426, 16, 0],
                [len(traced), sum(r["steps"] + r.get("empty_replies", 0) for r in traced),
                 sum(r["tool_calls"] for r in traced), sum(r["tool_errors"] for r in traced),
                 sum(bool(r["api_error"]) for r in traced)], 0),
               ("tracing, the linked question: tool errors; all 3 samples agreed; right", [1, 1, 1],
                [linked["tool_errors"], linked["confidence"] >= 1 - 1e-3, linked["correct"]], 0),
               ("the probe: new phrasings", [27], [len(rows(f"{S31}-factory_probe_t0"))], 0)]
    # Claude Haiku 5.5 beside gpt-oss-120b (headless Claude Code; the same prompt, tools, vote and scorers). It adds
    # columns to most answers, so its factory results are scored with the answer contained (results/lenient/), which
    # gives gpt-oss-120b and the fine-tuned 27B the same numbers as exact columns, run by run (the third group)
    H, UN = F.HAIKU_RUNS, ("manufacturing_ja", "spider_dev_ja", "bird_dev_ja")

    def lenient(name: str) -> list[dict]:  # results/lenient/: the answer contained (rescore_lenient.py)
        return read_jsonl(RESULTS / "lenient" / f"{name}.jsonl")

    def safe_of(recs: list[dict], guard: str = "mismatch") -> float:
        return 100 * summarize(recs, a, guard=guard)["chosen"]["automation_rate"]

    hk = [lenient(f"{H}_t{t}") for t in range(3)]  # its 3 factory runs, answer contained
    hk_all = [r for recs in hk for r in recs]
    hk_agreed = [r for r in hk_all if agreed(r)]
    hk_unseen = [r for s in UN for r in lenient(f"{H}-{s}_t0")]

    def pooled_p(m: str) -> float:  # McNemar, answer contained, the 3 runs paired by run and question: m vs Haiku
        x, y = [], []
        for t in range(3):
            ra, rb = {r["id"]: r["correct"] for r in lenient(f"{m}_t{t}")}, {r["id"]: r["correct"] for r in hk[t]}
            x += [ra[i] for i in sorted(ra)]
            y += [rb[i] for i in sorted(ra)]
        return mcnemar_exact(x, y)["p_value"]

    def unseen_pair(m: str, s: str) -> dict:  # McNemar on one unseen database (lenient): m is A, Haiku B
        o, h = {r["id"]: r["correct"] for r in lenient(f"{m}-{s}_t0")}, {r["id"]: r["correct"] for r in lenient(f"{H}-{s}_t0")}
        return mcnemar_exact([o[i] for i in sorted(o)], [h[i] for i in sorted(o)])

    stated = [r for t in range(3) for r in read_jsonl(RESULTS / "stated" / f"{H}_t{t}.jsonl")]  # 351 × 3 samples
    h_cost = statistics.mean(r["cost_usd"] for r in hk_all)  # tokens × Anthropic's list price (prices.json)
    h_ground = read_jsonl(RESULTS / "grounded" / f"{H}_t0.jsonl")
    h_cat = {r["id"]: r["category"] for r in rows(f"{H}_t0")}
    h_ungrounded = [r for r in h_ground if not r["grounded"]]
    h_effect = {"prevented": 0, "missed": 0}  # what the guardrail did to the answers confidence alone would send
    for recs in hk:
        chosen = summarize(recs, a, guard="mismatch")["chosen"]
        if chosen["meets_target"]:
            e = guard_effect(recs, threshold=chosen["threshold"], guard="mismatch")
            h_effect = {k: h_effect[k] + e[k] for k in h_effect}
    checks += [("haiku, factory accuracy, answer contained: runs, mean; exact columns, mean",
                [84.6, 80.3, 75.2, 80.1, 2.8], [acc(r) for r in hk] + [statistics.mean(acc(r) for r in hk),
                                                  statistics.mean(acc(rows(f"{H}_t{t}")) for t in range(3))], pct),
               ("haiku, safe automation, answer contained: runs, mean; confidence only; exact columns",
                [28.2, 25.6, 19.7, 24.5, 24.5, 0.0],
                [safe_of(r) for r in hk] + [statistics.mean(safe_of(r) for r in hk),
                                            statistics.mean(safe_of(r, "off") for r in hk),
                                            statistics.mean(safe_of(rows(f"{H}_t{t}")) for t in range(3))], pct),
               ("haiku: gpt-oss and the fine-tuned 27B score the same with exact columns and the answer contained, "
                "accuracy and safe automation, every factory run", [1, 1],
                [all(acc(rows(f"{m}_t{t}")) == acc(lenient(f"{m}_t{t}"))
                     and safe(f"{m}_t{t}") == safe_of(lenient(f"{m}_t{t}")) for t in range(3)) for m in (BIG, S31)], 0),
               ("haiku, paired p (answer contained, runs pooled) vs gpt-oss and vs the fine-tuned 27B: below 0.0001",
                [0, 0], [pooled_p(BIG), pooled_p(S31)], 0.0001),
               ("haiku, the vote: answers all 3 samples agree on, of; wrong among them", [87, 351, 1],
                [len(hk_agreed), len(hk_all), sum(not r["correct"] for r in hk_agreed)], 0),
               ("haiku, the vote: wrong when the samples agree / split, %", [1.1, 26.1],
                [100 - acc_where(hk_all, agreed), 100 - acc_where(hk_all, lambda r: not agreed(r))], pct),
               # "a quarter of the questions" agree; "the other three quarters" go to an analyst (escalated, mean)
               ("haiku, the vote: share agreed; share escalated", [0.25, 0.75],
                [len(hk_agreed) / len(hk_all),
                 statistics.mean(summarize(r, a, guard="mismatch")["chosen"]["escalation_rate"] for r in hk)], 0.01),
               ("haiku, 2-of-3 majorities over its 3 runs (answer contained): wrong, all", [21, 160],
                [sum(not r["correct"] for run in hk for r in majority(run)), sum(len(majority(run)) for run in hk)], 0),
               ("haiku, the threshold the 1% limit picks in each run: all 3 agree", [1.0, 1.0, 1.0],
                [summarize(r, a, guard="mismatch")["chosen"]["threshold"] for r in hk], 0),
               ("haiku, the guardrail over its runs: wrong answers blocked; wrong agreed answers let through", [0, 1],
                [h_effect["prevented"], h_effect["missed"]], 0),
               ("haiku samples, %: right then a check scored; the SQL its answer states right", [18.2, 95.1],
                [100 * statistics.mean(r[k] for r in stated) for k in ("earlier_ok", "stated_ok")], pct),
               ("haiku, unseen, lenient: manufacturing, Spider dev, BIRD dev; BIRD dev's flagged", [39.6, 49.3, 41.1, 32.6],
                [acc(lenient(f"{H}-{s}_t0")) for s in (*UN, "bird_dev_ja_flagged")], pct),
               ("haiku, unseen, strict: manufacturing, Spider dev, BIRD dev", [7.9, 17.3, 10.0],
                [acc(rows(f"{H}-{s}_t0")) for s in UN], pct),
               ("haiku, unseen, paired p below 0.0001: vs gpt-oss and the fine-tuned 27B on each database; vs the "
                "untrained 27B on Spider dev and BIRD dev", [0] * 8,
                [unseen_pair(m, s)["p_value"] for m in (BIG, S31) for s in UN]
                + [unseen_pair(BASE, s)["p_value"] for s in UN[1:]], 0.0001),
               ("haiku, unseen: the untrained 27B ahead of it on Spider dev and BIRD dev", [1, 1],
                [unseen_pair(BASE, s)["only_a"] > unseen_pair(BASE, s)["only_b"] for s in UN[1:]], 0),
               ("haiku, unseen: right when all 3 samples agree", [62.8], [acc_where(hk_unseen, agreed)], pct),
               ("haiku, cost: $ a question at Anthropic's list price", [0.0041], [h_cost], 0.00005),
               ("haiku, cost: $ a month at this volume", [4.08], [h_cost * a["questions_per_month"]], 0.005),
               ("haiku, cost: a multiple of gpt-oss's (whole)", [5], [h_cost / cost[BIG]], 0.5),
               ("haiku, cost: a share of the fine-tuned 27B's", [0.5], [h_cost / cost[S31]], 0.05),
               ("haiku, a factory question: median seconds; tokens read, written (thousands)", [8.5, 28.0, 2.6],
                [statistics.median(r["latency_s"] for r in hk_all),
                 statistics.mean(r["input_tokens"] for r in hk_all) / 1000,
                 statistics.mean(r["output_tokens"] for r in hk_all) / 1000], pct),
               ("haiku reads more tokens a question than either open model", [1],
                [statistics.mean(r["input_tokens"] for r in hk_all) > max(tok[m][0] for m in (S31, BIG))], 0),
               ("haiku, compare run 1: factory exact, contained; Spider dev exact, contained", [2.6, 84.6, 17.3, 49.3],
                [acc(rows(f"{H}_t0")), acc(hk[0]), acc(rows(f"{H}{sp}_t0")), acc(lenient(f"{H}{sp}_t0"))], pct),
               ("haiku, compare run 1, grounded re-scored: factory, Spider dev; factory as logged", [69.2, 64.3, 26.5],
                [share(h_ground, "grounded"), share(read_jsonl(RESULTS / "grounded" / f"{H}{sp}_t0.jsonl"), "grounded"),
                 share(rows(f"{H}_t0"), "grounded")], pct),
               ("haiku, compare run 1: ungrounded factory answers; of them, quarter questions", [36, 32],
                [len(h_ungrounded), sum(h_cat[r["id"]] == "quarter" for r in h_ungrounded)], 0),
               ("haiku, compare run 1, factory: tokens a question (thousands); seconds a question", [30.2, 8.8],
                [per_q(H, "", tokens) / 1000, per_q(H, "", lambda r: r["latency_s"])], pct)]
    # Claude Haiku 5.5 without the glossary: one run, as gpt-oss-120b's (run_eval.py without --glossary), scored with
    # the answer contained; its glossary effect is measured against its first glossary run, as gpt-oss's
    h0, h0_strict = lenient(f"{F.HAIKU0_RUNS}_t0"), rows(f"{F.HAIKU0_RUNS}_t0")

    def paired_p(x: list[dict], y: list[dict]) -> float:  # McNemar on two runs of the same questions, by id
        a_, b_ = {r["id"]: r["correct"] for r in x}, {r["id"]: r["correct"] for r in y}
        return mcnemar_exact([a_[i] for i in sorted(a_)], [b_[i] for i in sorted(a_)])["p_value"]

    h0_on = summarize(h0, a, guard="mismatch")["chosen"]
    qmiss = [r for run in hk for r in run if r["category"] == "quarter" and not r["correct"]]
    fy0_wrong = [r for r in h0 if r["category"] == "fiscal_year" and not r["correct"]]
    checks += [("haiku without the glossary: accuracy, answer contained and exact columns; with it, run 1",
                [65.8, 1.7, 84.6], [acc(h0), acc(h0_strict), acc(hk[0])], pct),
               ("the glossary's paired p: Claude Haiku 5.5's run 1", [0.0003], [paired_p(h0, hk[0])], 0.00005),
               ("the glossary's paired p: gpt-oss's run 1, below 0.0001", [0], [paired_p(no_g, with_g)], 0.0001),
               ("haiku, 年度 right without, with the glossary; 四半期 without, with (run 1); gpt-oss 四半期 with it",
                [43, 100, 42, 53, 100], [by_cat(h0, "fiscal_year"), by_cat(hk[0], "fiscal_year"), by_cat(h0, "quarter"),
                                         by_cat(hk[0], "quarter"), by_cat(with_g, "quarter")], 0.5),
               ("haiku without the glossary: wrong 年度 answers; of them, the guardrail's period mismatch", [8, 6],
                [len(fy0_wrong), sum(r["guard_verdict"] == "mismatch" for r in fy0_wrong)], 0),
               ("haiku without the glossary: safe automation, confidence only, + the guardrail; exact columns", [0.0, 14.5, 0.0],
                [safe_of(h0, "off"), safe_of(h0), safe_of(h0_strict)], pct),
               ("haiku without the glossary: wrong agreed answers the guardrail blocked; the threshold", [3, 1.0],
                [guard_effect(h0, threshold=h0_on["threshold"], guard="mismatch")["prevented"], h0_on["threshold"]], 0),
               ("haiku's glossary runs: quarter misses over 3 runs; of them, the wrong period (the guardrail's mismatch)",
                [63, 6], [len(qmiss), sum(r["guard_verdict"] == "mismatch" for r in qmiss)], 0),
               ("the factory test: every quarter question asks for downtime by cause, and no other asks by cause", [1, 1],
                [all("原因" in r["question"] and "停止" in r["question"] for r in hk[0] if r["category"] == "quarter"),
                 not any("原因" in r["question"] for r in hk[0] if r["category"] != "quarter")], 0),
               ("gpt-oss without the glossary automates the same under both rules", [1],
                [safe_of(no_g) == safe_of(lenient(f"{F.BIG0_RUNS}_t0"))], 0)]
    # The factory database slide (FACTORY_ROWS and its bullets), from data/factory.db: each table's rows; the counts the
    # table and bullets state; each value they name; its first and last day (three fiscal years); the quoted questions
    import sqlite3
    db = sqlite3.connect(f"file:{ROOT / 'data' / 'factory.db'}?mode=ro", uri=True)
    col = lambda sql: [r[0] for r in db.execute(sql)]  # noqa: E731
    named = {"東京第一工場": "東京都", "名古屋工場": "愛知県"}
    checks += [("the factory database: rows in 工場, 製品, 設備, 生産実績, 停止記録", [5, 8, 20, 3288, 665],
                [col(f'SELECT COUNT(*) FROM "{t}"')[0] for t in ("工場", "製品", "設備", "生産実績", "停止記録")], 0),
               ("the factory database: product categories; machines in each plant (fewest, most); stop causes", [3, 4, 4, 4],
                [len(set(col('SELECT 製品区分 FROM 製品'))), min(n := col('SELECT COUNT(*) FROM 設備 GROUP BY 工場ID')), max(n),
                 len(set(col('SELECT 原因 FROM 停止記録')))], 0),
               ("the factory database: the named plants' prefectures, categories, machines and causes are its own", [1, 1, 1, 1],
                [all(col(f"SELECT 所在地 FROM 工場 WHERE 工場名 = '{k}'") == [v] for k, v in named.items()),
                 set(col('SELECT 製品区分 FROM 製品')) == {"電子部品", "樹脂部品", "金属部品"},
                 set(col('SELECT 設備名 FROM 設備')) == {"プレス機", "射出成形機", "検査装置", "搬送ロボット"},
                 set(col('SELECT 原因 FROM 停止記録')) == {"設備故障", "材料不足", "品質異常", "段取り替え"}], 0),
               ("the factory database: first and last production and stop days (April 2023 to March 2026)",
                [20230401, 20260331, 20230401, 20260331],
                [int(col(f'SELECT {f}({c}) FROM {t}')[0].replace("-", "")) for t, c in (("生産実績", "生産日"), ("停止記録", "停止日"))
                 for f in ("MIN", "MAX")], 0),
               ("the factory slide's two example questions are factory test questions", [1, 1],
                [q in {r["question"] for r in read_jsonl(ROOT / "data" / "factory_eval.jsonl")} for q in FACTORY_EXAMPLES], 0)]
    # The appendix's factory tables (fig_schema and its bullets): records a day, days with a stop; the joins the bullets
    # name (a foreign key each, and no plant column in 停止記録); the values they quote; 2025年度 as a range of strings,
    # which the guardrail accepts (the calendar year it escalates); the gold SQL's * 1.0 on every rate, and the 0 SQLite
    # returns without it; the logistics database's five tables
    from ja_sql.calendar_guard import calendar_check
    days = col("SELECT COUNT(DISTINCT 生産日) FROM 生産実績")[0]
    fks = {(t, r[3], r[2]) for t in ("生産実績", "設備", "停止記録") for r in db.execute(f'PRAGMA foreign_key_list("{t}")')}
    fy = "2025年度の生産数の合計は？"
    fy_sql = "SELECT SUM(生産数) FROM 生産実績 WHERE 生産日 BETWEEN '{}' AND '{}'".format
    rates = [r["gold_sql"] for r in read_jsonl(ROOT / "data" / "factory_eval.jsonl") if r["category"] == "rate"]
    lg = sqlite3.connect(f"file:{ROOT / 'data' / 'logistics.db'}?mode=ro", uri=True)
    lg_tables = [r[0] for r in lg.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")]
    lg.close()
    checks += [("the factory tables: records a day in 生産実績 (fewest, most); stops on one day, at most", [3, 3, 1],
                [min(n := col("SELECT COUNT(*) FROM 生産実績 GROUP BY 生産日")), max(n),
                 max(col("SELECT COUNT(*) FROM 停止記録 GROUP BY 停止日"))], 0),
               ("the factory tables: days with a stop, % (about 60)", [60],
                [100 * col("SELECT COUNT(DISTINCT 停止日) FROM 停止記録")[0] / days], 1),
               ("the factory tables: the joins named: 生産実績.製品ID → 製品, 停止記録.設備ID → 設備, 設備.工場ID → 工場, "
                "生産実績.工場ID → 工場; no plant column in 停止記録", [1, 1, 1, 1, 1],
                [("生産実績", "製品ID", "製品") in fks, ("停止記録", "設備ID", "設備") in fks,
                 ("設備", "工場ID", "工場") in fks, ("生産実績", "工場ID", "工場") in fks,
                 "工場ID" not in [r[1] for r in db.execute('PRAGMA table_info("停止記録")')]], 0),
               ("the factory tables: the quoted names are a plant, a category and a machine", [1, 1, 1],
                [col("SELECT COUNT(*) FROM 工場 WHERE 工場名 = '名古屋工場'")[0] == 1,
                 col("SELECT COUNT(*) FROM 製品 WHERE 製品区分 = '電子部品'")[0] > 0,
                 col("SELECT COUNT(*) FROM 設備 WHERE 設備名 = 'プレス機'")[0] > 0], 0),
               ("the factory tables: 2025年度 as 2025-04-01 to 2026-03-31 passes the guardrail; the calendar year doesn't",
                [1, 1], [calendar_check(fy, fy_sql("2025-04-01", "2026-03-31"))["verdict"] == "ok",
                         calendar_check(fy, fy_sql("2025-01-01", "2025-12-31"))["verdict"] == "mismatch"], 0),
               ("the factory tables: every rate's gold SQL multiplies by 1.0; without it SQLite returns 0", [1, 0],
                [bool(rates) and all("* 1.0 / SUM(" in r for r in rates),
                 col("SELECT SUM(不良数) / SUM(生産数) FROM 生産実績")[0]], 0),
               ("the factory tables: the logistics database's tables, the five named", [5, 1],
                [len(lg_tables), lg_tables == ["倉庫", "商品", "出荷実績", "配送車", "遅延記録"]], 0)]
    db.close()
    # A group fails when any number is off by more than its tolerance (the 1e-9 absorbs float error), or when it
    # recomputes a different count of numbers than the text states (zip alone would compare the shorter list only)
    bad =[(label, want, [round(g, 4) for g in got]) for label, want, got, tol in checks
           if len(got) != len(want)
           or any(w is None or abs(g - w) > tol + 1e-9 for g, w in zip(got, want))]  # None: not filled in yet
    if bad:
        raise SystemExit("the report's numbers differ from the results:\n" + "\n".join(f"  {b}" for b in bad))
    print(f"check: the report's numbers match the logged results ({len(checks)} groups)")


def preset_name() -> str:
    """The custom-chart preset's name, versioned by the spec, so a changed spec gets a new preset.

    The suffix is the first 8 hex digits of the SHA-256 of the spec's JSON (keys sorted, so the same spec always gives
    the same name). Saving a name twice fails (see ensure_preset()), so a changed spec needs a new name."""
    from report_figures import spec
    return "report-figure-" + hashlib.sha256(json.dumps(spec(), sort_keys=True).encode()).hexdigest()[:8]


def ensure_preset(api) -> str:
    """Save report_figures.spec() as a custom-chart preset of the entity, or find it saved, and return its ID
    ("entity/name"), which every figure panel names as its chart. spec_type "vega2" is W&B's type for Vega and
    Vega-Lite specs; access "public" makes it readable beyond the entity, so whoever the report is shared with can
    draw its panels."""
    from report_figures import spec
    name = preset_name()
    try:
        return api.create_custom_chart(entity=ENTITY, name=name, display_name=f"Report figure ({name[-8:]})",
                                       spec_type="vega2", access="public", spec=json.dumps(spec()))
    except Exception as e:  # noqa: BLE001 - the same spec was saved before: reuse it
        # Forge reports a re-saved preset as a database "Duplicate entry"; other W&B servers say it already exists
        if not any(s in str(e).lower() for s in ("exist", "already", "duplicate entry")):
            raise
        return f"{ENTITY}/{name}"  # the ID create_custom_chart returns


def log_figures(figs: dict, signals: list[list], resume: str | None = None) -> str:
    """Log each figure as a table in the run's summary, where the report's charts read it (summaryTable): logging
    a table to the history doesn't put it in the summary. The signals on live traffic (signals_table(), one signal a
    line), the scoring rules (SCORING_RULES, one rule a line) and what the factory database holds (FACTORY_ROWS, one
    table a line) go in as tables of their own (report_tables()), which the report shows
    as W&B table panels. With resume, update that run instead of starting one."""
    import wandb
    from report_figures import COLUMNS
    # A new run, or with resume that run again (resume="must": fail rather than start a new run if the ID doesn't
    # exist). entity None: the account's default entity. The config records the figures, the script that drew them
    # and the preset that draws them in the report.
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="report-figures",
                     name="report-figures" if LANG == "en" else f"report-figures-{LANG}",
                     id=resume, resume="must" if resume else None,
                     config={"figures": sorted(figs), "drawn_by": "scripts/report_figures.py", "preset": preset_name()})
    # each figure's shapes under its key (the panel's tableKey)
    run.summary.update({k: wandb.Table(columns=COLUMNS, data=f.table()) for k, f in figs.items()})
    for key, (columns, rows) in report_tables(signals).items():
        run.summary[key] = wandb.Table(columns=columns, data=rows)
    run.finish()  # uploads everything; the server's copy of the summary catches up later (wait_for_tables())
    return run.id


def compare_page(evals: tuple[str, ...]) -> str:
    """Weave's comparison page of evaluation calls (the first is the baseline), on its summary tab. The IDs go in as a
    URL-encoded JSON list: ["a","b",...]."""
    ids = "%2C".join(f"%22{e}%22" for e in evals)
    return f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/weave/compare-evaluations?evaluationCallIds=%5B{ids}%5D&tab=summary"


def judge_calibration() -> dict:
    """The likely-wrong judge (DeepSeek-V4.1-Flash) against the answer key, over the first factory run of each of 3
    models (setup_monitors.py --calibrate, results/monitor_calibration_DeepSeek-V4.1-Flash.json): answers, wrong
    and right ones, wrong ones flagged (caught), right ones flagged (false alarms)."""
    runs = json.loads((RESULTS / "monitor_calibration_DeepSeek-V4.1-Flash.json").read_text())["runs"].values()
    out = {k: sum(r[k] for r in runs) for k in ("answers", "wrong", "caught", "false_alarms")}
    return out | {"right": out["answers"] - out["wrong"]}


def signals_table() -> list[list]:
    """The signals on live traffic as table lines, one a signal or judge-free measure: what it tracks, how it's scored,
    when someone looks and why, and what the traffic of Dec 14 showed (results/signals_check.json, from
    signals_check.py). The reasons come from the judge's calibration, the business assumptions and the deployed
    configuration's 3 factory runs (p95 seconds a question as run_eval.py computes it; API errors)."""
    from ja_sql.business import load_assumptions
    s = json.loads((RESULTS / "signals_check.json").read_text())
    cal, run, lw, q = judge_calibration(), s["as_run"], s["likely_wrong"], s["quality_mean"]
    a = load_assumptions(ROOT / "business_assumptions.json")
    per_pct = 0.01 * a["questions_per_month"] * a["analyst_minutes_per_question"] / 60 * a["analyst_yen_per_hour"]
    runs = [read_jsonl(RESULTS / f"{BIG}_t{t}.jsonl") for t in range(3)]
    p95 = [sorted(r["latency_s"] for r in recs)[min(len(recs) - 1, int(0.95 * len(recs)))] for recs in runs]
    return [
        ["likely-wrong (tag)", "quality: a wrong number going out",
         "LLM judge: the question and the SQL the reply shows, with the 年度 rules and the glossary",
         f"any flag: open the trace; {lw['flags_a_day']} or more in a day: an incident",
         f"its definition, checked on factory answers on the Traces side: {cal['false_alarms']} false alarms on "
         f"{cal['right']} right "
         f"answers, so a flag is rarely noise; {cal['caught']} of {cal['wrong']} wrong ones caught: a net, not a gate",
         f"{lw['flagged']} of {lw['answered']} answers flagged; {run['answered_wrong']} wrong"],
        ["escalated (tag)", "hand-offs to an analyst", "LLM judge on the reply; checked against the agent's own "
         "escalation flag", "the day's share is 2 standard errors above the factory test's at the same answer policy",
         f"beyond that it's rarely chance; each 1% handed off costs about ¥{per_pct:,.0f} a month",
         f"matched the agent's flag on {s['escalated_tag']['agree']} of {s['turns']}; {run['real_escalated']} of "
         f"{run['real']} traffic questions handed off (gate {100 * run['gate']:.1f}%)"],
        ["response-quality (rating, 0 to 1)", "quality, generic", "LLM judge with a generic rubric, like Weave's preset",
         "no alert: watched only", "not checked against the truth: in the smoke run it rated a wrong answer 1.0",
         f"mean {q['answered_right']:.2f} on right answers, {q['escalated']:.2f} on hand-offs"],
        ["failed turns (no judge)", "errors", "the turn's status", "any",
         f"{sum(r['api_error'] for recs in runs for r in recs)} API errors in the factory test's "
         f"{sum(map(len, runs))} questions", f"{s['failed_turns']} of {s['turns']}"],
        ["p95 latency (no judge)", "performance", "the turn's duration, 3 samples in parallel",
         f"above {s['p95_gate_s']:.0f} s", f"the factory test: {min(p95):.1f} to {max(p95):.1f} s over 3 runs",
         f"{s['p95_latency_s']:.1f} s"],
    ]


def wait_for_tables(run_id: str, keys: list[str], timeout_s: int = 600) -> None:
    """The panels read each table from the run's summary on the server, which catches up a few minutes after the run
    ends; don't publish a report whose figures would be empty."""
    import time

    import wandb
    deadline = time.monotonic() + timeout_s
    while True:
        # a new Api each time: Api.run() caches the run it loaded, and with it a stale summary
        have = set(wandb.Api(timeout=60).run(f"{ENTITY}/{PROJECT}/{run_id}").summary.keys())
        missing = sorted(set(keys) - have)
        if not missing:
            return
        if time.monotonic() > deadline:
            raise SystemExit(f"run {run_id}: these tables never reached the summary: {missing}")
        print(f"waiting for {len(missing)} tables in the run summary ...")
        time.sleep(15)  # poll every 15 s, up to timeout_s (10 min by default)


def blocks(fig_run: str, preset: str) -> list:
    """The report's blocks (wandb_workspaces.reports.v2), in the deck's order. fig_run is the figures run whose tables
    the panels draw; preset is the custom-chart preset's ID. Building them calls no W&B API, so a dry run passes
    placeholders.

    Helpers come first (text, a figure panel, the training run's live charts, the training rows), then the sections.
    check() verifies the numbers computed from the logged results and the training run; a few quoted from other
    sources (list prices, the translation and gold-query counts) are not checked."""
    import wandb_workspaces.reports.v2 as wr
    from report_figures import COLUMNS, SIZES
    # the drawn tables' heights follow their wrapped lines, which depend on the language: sized as built
    SIZES = {**SIZES, **{k: (f.w, f.h) for k, f in table_figures().items()}}
    E, P = ENTITY, PROJECT
    # The block types by short names, their text in the report's language (T(): as written in English)
    def h1(text: str):
        return wr.H1(T(text))

    def h2(text: str, **kw):  # a collapsed heading holds its blocks, less any the report leaves out (OMIT)
        if "collapsed_blocks" in kw:
            kw["collapsed_blocks"] = [b for b in kw["collapsed_blocks"] if b is not None]
        return wr.H2(T(text), **kw)

    def section(title: str, *body) -> list:  # a heading and its blocks, collapsed under it where COLLAPSE says so
        return [h2(title, collapsed_blocks=list(body))] if title in COLLAPSE else [h2(title), *body]

    def callout(text: str):
        return wr.CalloutBlock(T(text))

    def p(x):  # text, or a list of text and links (localized())
        return wr.P(T(x) if isinstance(x, str) else localized(x))

    def localized(parts: list) -> list:
        """A paragraph of text and links (wr.Link) in the report's language. Japanese translates it whole, as a
        template with {0}, {1} where the links go (its word order moves them), then splits it back into text and
        links with translated labels."""
        if not TR:
            return parts
        links = [x for x in parts if not isinstance(x, str)]
        n = iter(range(len(links)))
        template = "".join(x if isinstance(x, str) else f"{{{next(n)}}}" for x in parts)
        out = []
        for piece in re.split(r"(\{\d+\})", TR(template)):
            if re.fullmatch(r"\{\d+\}", piece):
                link = links[int(piece[1:-1])]
                out.append(wr.Link(TR(link.text), link.url))
            elif piece:
                out.append(piece)
        return out

    def raw_md(text: str):  # escape $ and ~ so they print as written (no inline math, no strikethrough)
        return wr.MarkdownBlock(text.replace("$", "\\$").replace("~", "\\~"))

    def md(text: str):  # None: a block the report leaves out (OMIT), dropped from the list below
        return None if text in OMIT else raw_md(T(text))

    def note(text: str):  # the slide's footnote
        return None if text in OMIT else raw_md(f"*{T(text)}*")

    def chart(key: str):
        """One figure as a full-width custom-chart panel: the preset draws the table logged under key in the figures
        run's summary. The height follows the figure's aspect ratio at the assumed PANEL_PX width, plus the title bar,
        in grid rows (a panel n rows tall is n × 48 - 16 px, one gap fewer than rows: hence the + 16)."""
        w, h = SIZES[key]
        rows = math.ceil((PANEL_PX * h / w + CHROME_PX + 16) / ROW_PX)
        # query: the table logged under key in the run's summary; chart_name: the preset's ID; chart_fields: each
        # ${field:NAME} in the spec reads the column NAME; layout: all 24 columns of the grid, rows tall
        panel = wr.CustomChart(query={"summaryTable": {"tableKey": key}}, chart_name=preset,
                               chart_fields={c: c for c in COLUMNS}, chart_strings={},
                               layout=wr.Layout(x=0, y=0, w=24, h=rows))
        # a run set of the figures run alone (Metric('ID') is the run ID), so the panel draws that run's table and no
        # other's; hide_run_sets hides the run-set selector under the panel
        return wr.PanelGrid(runsets=[wr.Runset(E, P, "Report figures", query="",
                                               filters=f"Metric('ID') == '{fig_run}'")],
                            panels=[panel], hide_run_sets=True)

    def live(label: str, url: str):
        return p(["Live in W&B: ", wr.Link(label, url), "."])

    def part(title: str, subtitle: str = "") -> list:  # the deck's dark section slides
        return [wr.HorizontalRule(), h1(title)] + ([p(subtitle)] if subtitle else [])

    def training_charts():
        """The training run's own curves, drawn live by W&B from the run's per-step history (sft/*). GPU utilization
        and tensor-core activity are system metrics keyed by the training worker's name, so they are matched by a
        pattern."""
        # exponential smoothing (factor 0.8) for the noisy per-step curves; the raw values stay visible, faint
        smooth = {"smoothing_factor": 0.8, "smoothing_type": "exponential", "smoothing_show_original": True}
        # (title, metric, smoothing); the learning rate and peak memory need none
        plots = [("Training loss", "sft/loss/train", smooth), ("Learning rate", "sft/loss/learning_rate", {}),
                 ("Gradient norm", "sft/loss/grad_norm", smooth),
                 ("Tokens per second", "sft/throughput/train_logical_tok_per_s", smooth),
                 ("Peak GPU memory (bytes)", "sft/pipeline/peak_memory_bytes", {})]
        # by training step: 3 panels in the first row, each 8 of the grid's 24 columns wide, then 2 of 12; 6 rows tall
        spots = [(0, 0, 8), (8, 0, 8), (16, 0, 8), (0, 6, 12), (12, 6, 12)]  # (x, y, width)
        panels = [wr.LinePlot(title=T(t), x="sft/gradient_step", y=[k], **kw, layout=wr.Layout(x=x, y=y, w=w, h=6))
                  for (t, k, kw), (x, y, w) in zip(plots, spots, strict=True)]
        # The third row, side by side: GPU utilization and the share of time the tensor cores were active
        # (pipeTensorActive, which W&B's own system panel shows as GPU Tensor HMMA Active), by wall-clock time: system
        # metrics are sampled over time, not per step. The trailing / keeps only series keyed by a worker
        # (system.gpu.0.gpu/l:<worker>): unkeyed ones come from the Mac that submitted the job
        # (setup_workspaces.worker_gpu).
        for i, (t, m) in enumerate([("GPU utilization (%)", "gpu"), ("Tensor cores active (%)", "pipeTensorActive")]):
            panels.append(wr.LinePlot(title=T(t), x="WallTime", metric_regex=rf"^system[./]gpu\.0\.{m}/",
                                      layout=wr.Layout(x=12 * i, y=12, w=12, h=6)))
        # a run set of the training run alone (its run ID is its name)
        return wr.PanelGrid(runsets=[wr.Runset(E, P, "Training run", filters=f"ID == '{F.TRAINING_RUN}'")],
                            panels=panels, hide_run_sets=True)

    def training_example() -> list:
        """One row of the training data as the model saw it, straight from the dataset Artifact, as bullets
        (conversation_md()), then what it teaches. The closing line's claims are checked against the row."""
        ex = F.training_example()  # None until the dataset Artifact is downloaded (main() does it when publishing)
        if ex is None:
            return [md(NO_EXAMPLE)]
        calls = [tc["function"] for m in ex["messages"] if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
        final = json.loads([c for c in calls if c["name"] == "run_sql"][-1]["arguments"])["sql"]
        if not ("2025-04-01" in final and "2026-03-31" in final
                and any(m["role"] == "tool" and m["content"].startswith("ERROR") for m in ex["messages"])):
            raise SystemExit("the training example no longer shows the fiscal-year dates and a fixed error")
        head, tail = EXAMPLE_SQL.split(" … ")  # Part 1 quotes the row's question and its final query, shortened
        if ex["question"] != EXAMPLE_Q or not (final.startswith(head) and final.endswith(tail)):
            raise SystemExit("Part 1's fine-tuning example (EXAMPLE_Q, EXAMPLE_SQL) no longer matches the training row")
        return [md(f"**One row of sft-mix-v3.1, as the model saw it** ([all 15,933 rows]({DATA_FILES})): a "
                   f"fiscal-calendar example on the `{ex['db']}` database, every turn in order."),
                raw_md(conversation_md(ex)),  # translated as it is written (conversation_md())
                md("**What it teaches:** 2025年度 means April 2025 to March 2026 (the query's BETWEEN '2025-04-01' AND "
                   "'2026-03-31'), and a failed query is read, fixed and run again: the habits the agent needs on a "
                   "database it has never seen.")]

    # The sections in the deck's order: "# N" is the slide's number in the deck, and part() opens each part. A section
    # is an H2 (the slide's title), then its text, figure panels (chart()), callouts and a footnote (note()).
    out = [
        # the code, first; the empty paragraphs (p("")) are the user's spacing from W&B's editor
        p(["The code: ", wr.Link("github.com/ronantakizawa/coreweavedemo", REPO)]),
        # 2
        *section("Agenda", p(""), md("""1. **Project overview:** the assistant and what it showed, the data it analyzes, why this project, and how it's measured
2. **Part 1: The agent and the fine-tuned model:** the training architecture; the glossary, the 3-sample vote and the 年度 guardrail; the training run on CoreWeave Serverless SFT
3. **Part 2: Evaluations and results:** the factory database behind the test, the fine-tuned 27B vs gpt-oss-120b and Claude Haiku 5.5, unseen databases, comparing evaluations in Weave, what the glossary and the guardrail add, signals on live traffic
4. **Part 3: Business and cost:** the AI cost per question at list prices, why the fine-tuned 27B has potential for customers with limited compute, running either model on its own GPUs (CoreWeave or on-prem)
5. **Design decisions:** the bets this project made and what each bought
6. **Part 4: Benefits of CoreWeave Forge:** the CoreWeave tools used and where, and how this project captured Forge's benefits
7. **Final remarks:** next steps
8. **Appendix:** the agent's three tools, the factory database's tables, tracing in Weave, where the training and test data come from, what the training run records, how fine-tuning learns, how the loss changes the model, how an answer is scored, the cost analysis and the libraries behind this report""")),

        # Project overview: the project in detail (3); why this project, and the three numbers every result is given in
        # (4); the four parts (6). Every number checked in check()
        *part("Project overview"),
        # 3
        h2("A Japanese analytics assistant, built with W&B"),
        p(""),
        md("""**The project in detail:**

- **Build:** A data analytics agent for a manufacturing agent that supports answering Japanese questions.
- **Train:** a LoRA on Qwen3.8-27B with CoreWeave Serverless SFT, nothing to provision; the run's loss, throughput and GPU metrics in W&B Models, the data and the LoRA as Artifacts
- **Evaluate:** Weave evaluations of 117 held-out questions, 3 runs each, scored by executing the SQL, the open models served by W&B Inference and Claude Haiku 5.5 through Claude Code; measured as safe automation and monthly saving
- **Guard:** escalate (hand the question to an analyst instead of answering) when the 3 samples disagree, or when they agree on the wrong 年度 period (the 年度 guardrail)
- **Result:** the fine-tuned 27B (a quarter of the size) ties gpt-oss-120b on the factory questions (97.7% vs 98.6%, p = 0.58) and beats Claude Haiku 5.5 with the same glossary and guardrail (80.1%); fine-tuning takes the same 27B from 86.0% and no safe automation to 88.0% answered automatically and correctly.
- **Glossary and guardrail:** the glossary, a 3-sample vote and the 年度 guardrail take gpt-oss-120b from 0.0% to 98.6% answered automatically and correctly, with 1 wrong answer in 351 (0.3%); Claude Haiku 5.5, from 0.0% to 24.5%"""),
        # added: what the database holds, so the agent's domain is plain before why and how it's measured
        h2("The data: a manufacturer's database"),
        chart("fig_factory_data"),
        md(f"""- **A manufacturer's daily records:** what 5 plants made and how much of it was defective, and when each of their 20 machines stopped and why, over three fiscal years (April 2023 to March 2026). Table names, column names and values are in Japanese, as in a Japanese company's own database
- **What a plant manager asks of it:** totals by fiscal year, half and quarter (年度, 上期/下期, 四半期), defect rates, downtime by cause, the top products. For example 「{FACTORY_EXAMPLES[0]}」 (the Sendai plant's defects in the first half of fiscal 2025) and 「{FACTORY_EXAMPLES[1]}」 (the Nagoya plant's machine downtime by cause in Q2 of fiscal 2024)"""),
        # 4
        h2("Why this project, and how it's measured"),
        md("""- **The aim:** demo a problem a likely CoreWeave customer has, and show how I can solve it with CoreWeave's tools, and what those tools bring
- **Why generic models fail:** Japanese business questions use their own calendar. 年度 (nendo) is the fiscal year, April to March, so 「2025年度」 means April 2025 to March 2026, not calendar 2025; add its halves (上期/下期), its quarters (四半期), era years (令和) and Japanese table names. Customers may also request to keep models on-prem, where they can only fit a small finetuned model instead of a large generalist model."""),
        md("""**Three numbers, measured on every question:**

- **Accuracy:** of all questions, how often the model's final SQL was right. It ignores whether the answer was sent
- **Safe automation:** of all questions, how often the answer was sent automatically and was right. An answer is sent only if the samples agree enough and the guardrail passes
- **Grounded:** of all questions, how often every number in the reply appears in what the query returned. The query can be right and the reply still wrong: say the query returns 1,284 and the reply says 1,248, or quotes a total the query never computed. Years, dates and the numbers 1 to 12 aren't checked: they usually restate the question's period (2024年度, the 3rd quarter, March), not the data
- **Example:** the fine-tuned 27B is 97.7% accurate but only 88.0% safely automated: many of its right answers came from split votes, so they went to an analyst. gpt-oss-120b is 98.6% on both. Claude Haiku 5.5 is 80.1% and 24.5%, scored with the answer contained (the right columns among its columns), as it adds columns to most answers. Grounded, on each model's first factory run: the fine-tuned 27B 100%, gpt-oss-120b 98.3%, Claude Haiku 5.5 69.2%"""),
        # 6
        h2("The four parts"),
        md("""1. **Part 1:** The agent and the fine-tuned model
2. **Part 2:** Evaluations and results
3. **Part 3:** Business and cost
4. **Part 4:** Benefits of CoreWeave Forge"""),

        # 7
        # Part 1: the training architecture (9), the harness (the glossary, the 3-sample vote (10), the 年度 guardrail
        # (11)), the training run in W&B (15)
        *part("Part 1: The agent and the fine-tuned model", "Weave traces the agent; W&B Models tracks the fine-tune"),
        # 9
        h2("Training architecture: a LoRA fine-tune on CoreWeave Serverless SFT"),
        chart("fig_training"),
        note("scripts/train_sft_serverless.py (ART 0.5.24, ServerlessBackend), scripts/run_eval.py and "
             "scripts/pipeline_coreweave.sh (the evaluations, on W&B Inference). The LoRA's settings are in its "
             "Artifact (adapter_config.json)."),
        # added: the glossary
        h2("The glossary: what 年度 means, in six lines"),
        p("Besides the model, the agent has four parts: the system prompt with this glossary, the "
          "read-only SQL tools, the 3-sample vote and the 年度 guardrail. The glossary is the simplest: six lines "
          "of business-calendar rules added to the system prompt of every request, and of every training example, so "
          "the fine-tuned model learned with it."),
        md("""- **年度 (nendo), the fiscal year:** 「YYYY年度」 runs from April 1 of YYYY to March 31 of the next year. Japanese companies and the government plan and report by 年度, so 「2025年度」 is April 2025 to March 2026, not calendar 2025
- **上期 / 下期 (kamiki / shimoki), the fiscal halves:** 上期 is April to September, 下期 October to March
- **四半期 (shihanki), quarters of the fiscal year:** 第1四半期 (Q1) is April to June, Q2 July to September, Q3 October to December, Q4 January to March of the next year
- **令和 (Reiwa), the imperial era:** 令和N年 is the year 2018 + N, so 令和7年 is 2025
- **年 alone, the calendar year:** 「2025年」 without 度 is January to December
- **Rates:** answered as a decimal (0.0312), not a percentage"""),
        callout("Why it matters: off the shelf, gpt-oss-120b and Claude Haiku 5.5 read 「2024年度」 as the calendar year "
                "and get 57% and 43% of 年度 questions right; with these six lines, both 100%, and overall 82.1% → "
                "99.1% and, with the answer contained, 65.8% → 84.6% (Part 2: the biggest lever). "
                "What the glossary can't guarantee, the guardrail checks (two sections on)."),
        note("In the prompt the six rules are written in Japanese (src/ja_sql/agent.py, GLOSSARY). Accuracy: the factory "
             "test, each model's first run without and with the glossary (Claude Haiku 5.5 with the answer contained)."),
        # 10
        h2("Confidence = agreement of 3 samples"),
        p("Each question is answered 3 times, independently (temperature 0.7). The answer goes out when the samples "
          "agree: all 3 return the same rows, or 2 of 3 where that still keeps wrong answers under 1% (the threshold, "
          "below); otherwise the question is escalated to an analyst. Including this 3 sample agreement developed an agent that "
          "answers questions more accurately than without it."),
        chart("fig_agreement"),
        md("""**Why agreement:** the model can't say when it's wrong, so answering or escalating needs a signal measured on every answer:

- **It separates right from wrong:** on the factory test (3 runs), the fine-tuned 27B's answers were wrong 0.3% of the time when all 3 samples agreed and 12.1% when they split; gpt-oss-120b's, 0% and 8.3%; Claude Haiku 5.5's (answer contained), 1.1% and 26.1%, and its samples agreed on only 87 of 351
- **It works for any model:** it compares the rows the queries return, not the SQL text or the model's internals, so two different queries that return the same rows agree
- **It's cheap:** the 3 samples run in parallel; with gpt-oss-120b a question costs $0.00082, all 3 samples included (Claude Haiku 5.5: $0.0041)
- **Its blind spot:** all 3 samples can agree on the same mistake (a misread 年度, or the wrong column), hence the guardrail (next section). On databases never seen in training, agreed answers are right only 79.7% of the time for the fine-tuned 27B (gpt-oss-120b: 77.7%, Claude Haiku 5.5: 62.8%), so a new database starts with an analyst checking the answers

**Escalate = hand to an analyst:** the assistant doesn't answer. It replies 「担当者に確認します」 ("I'll check with the person in charge") with the reason (the samples disagree, or the period check failed), and the question goes to an analyst, who answers it the way it's done today: about 30 minutes, ¥3,000 of their time.

**The threshold:** the most automation with wrong answers at most 1%. Every measure is a share of all questions:

- **Safe automation:** answered automatically and correct
- **Wrong-answer rate:** answered automatically but wrong
- **Escalation rate:** handed to an analyst
- **Cost per question:** the AI cost of the 3 samples
- **Monthly saving:** today − (escalated + wrong + AI)

**How it's measured:** 117 factory questions in 7 categories, 3 runs per configuration, 4 scorers (execution accuracy, grounded numbers, efficiency, guardrail), the open models served by W&B Inference and Claude Haiku 5.5 through Claude Code, each sample a session limited to the same 3 tools. Same questions, tools, step limit, concurrency and scorer for every model; API errors counted separately; differences checked with a paired test on the same questions. When gpt-oss-120b replies with neither text nor a tool call, which happens on W&B Inference, the agent asks again (up to twice)."""),
        # 11
        h2("年度 guardrail: agreeing on the wrong period escalates"),
        p("The failure confidence can't stop: when all 3 samples read 「2025年度」 (fiscal 2025: April 2025 to March "
          "2026) as January to December, they agree on the same wrong range. The guardrail compares the SQL's dates "
          "with the period the question names, and escalates when they don't match."),
        chart("fig_guardrail"),
        md("""- **Three verdicts:** *ok* (the dates match: no change), *mismatch* (clearly different: escalate), *unverifiable* (no readable dates: counted)
- **A Weave guardrail:** a check on every answer before anyone sees it. The agent's draft answer is a traced Weave call, and the 年度 check is a Weave Scorer applied to that call (call.apply_scorer). Its verdict decides whether the answer goes out or to an analyst, and it's saved on the call's trace, so traces can be filtered by it. It's a rule, not a model, so it costs nothing per call
- **Checked on the gold SQL:** 0 false alarms on all 390 gold queries; calendar misreads, strftime('%Y') and wrong quarters all come out as mismatches"""),
        # 15
        # the run's headline tiles (fig_training_run), then its own curves, drawn live from the run (training_charts())
        h2("In W&B: the training run"),
        chart("fig_training_run"),
        p(""),
        training_charts(),
        note(f"The charts are the run's own logged data ({F.TRAINING_RUN}), drawn live by W&B: the training job on "
             "CoreWeave logged one row per step; smoothed curves show the raw values faint. GPU utilization and "
             "tensor-core activity come from the run's system metrics; tensor cores active is the training worker's "
             "pipeTensorActive, which W&B's own system panel shows as GPU Tensor HMMA Active (the same values: the "
             "training's matrix math is all half precision, bf16). Tiles: report_figures.training_run() over the "
             "3,984 steps; loss = mean of the first 10 and the last 100 steps. The job started its first step 1 h 30 "
             "min after it was submitted (the queue and the start-up). Settings (the run's config): a rank-8 LoRA, "
             "peak learning rate 2e-4 with cosine decay, batch 4, 1 epoch. No validation curve: the job was submitted "
             "with --no-validate (the config's val_set went unused); the held-out evaluations in Part 2 are its "
             "validation."),
        md("""**Reading the charts**, each with its average over the run.

*Top row, left to right:*

- **Training loss**, average 0.021: how well the model predicts the reference answers in the training data, computed only on the model's own turns (tool calls, SQL, final answers), not on the question or the tool results. It falls fast in the first few hundred steps, then flattens, so the average sits near the end value (0.014). Each step is only 4 examples, so the faint raw line is noisy; the bold line is smoothed. It shows the model learning, not generalizing: the held-out factory test measures that
- **Learning rate**, average 1.0e-4: the schedule as it actually ran, warming up over the first 10% of steps (about 400) to a peak of 2e-4, then following a cosine curve down toward zero. A warm-up and a cosine decay average out to about half the peak. It mainly proves the configuration was applied
- **Gradient norm**, average 0.20: the size of each step's gradient, how strongly that step's examples pushed on the weights. It is highest in the first steps, then stays low and flat: stable training. Its occasional spikes point to examples the model found surprising

*Bottom row:*

- **Tokens per second**, average 4,015 (the tile shows the median, 4,050): training throughput. It should be flat; dips mean the job was waiting on something, such as loading data or saving a checkpoint
- **Peak GPU memory (bytes)**, average 59 GB: the most GPU memory in use at each step. The frozen 27B base in bf16 takes about 56 GB; activations and the LoRA's training state come on top, and long examples make the peaks. The axis is in bytes, so 6e10 means 60 GB; the tile's 60.0 GiB is the highest step, 64 GB
- **GPU utilization (%)**, average 92% (the tile shows the median, 100%): how busy the training worker's GPU was. It is idle while the job starts up and in short pauses, which pulls the average below the median. The chart leaves out the Mac that submitted the job
- **Tensor cores active (%)**, average 47%: the share of time the GPU's tensor cores, the units that do the training's matrix math, were busy. GPU utilization only says the GPU was running something (92%); this says how much of its math capacity the training used: about half. The rest of the time it moves data in and out of memory or runs work that isn't matrix math. It drops to 0 when the job pauses: every 500 steps it stops for about 12 s to save a checkpoint, and now and then it waits a second or two between steps"""),
        p(["Live in W&B: ", wr.Link("the training run", TRAINING_URL), " and ",
           wr.Link("its workspace view (every logged metric, GPU system metrics)", VIEWS["training"]), "."]),

        # 16
        # Part 2: the benchmark (17), the fine-tuned 27B against gpt-oss-120b and Claude Haiku 5.5 on the factory test (18) and on
        # unseen databases (19), safe automation per run (20), what the glossary (21) and the guardrail (22) add, the
        # signals on live traffic
        *part("Part 2: Evaluations and results",
              "The fine-tuned 27B against gpt-oss-120b and Claude Haiku 5.5, on the same questions"),
        # added: what the test questions ask about
        h2("The factory database behind the test"),
        md("""- **What the questions ask about:** a synthetic SQLite database of a manufacturer, generated for this project with fixed seeds: plants, products, machines, daily production and machine downtime. The 117 test questions and the 27 probe phrasings ask about it
- **Never in training:** besides Spider and BIRD (two public benchmarks for turning questions into SQL: public databases, with questions and SQL written by people), the training data uses a logistics database of the same shape (warehouses, goods, shipments, delivery vehicles, delays); the factory database stays out, so the test measures what carries over to a database the model was never trained on
- **How the agent reads it:** through its three tools only: list_tables, get_schema (the CREATE statement and 3 sample rows) and run_sql (read-only, at most 20 rows). Table and column names are Japanese, as in a Japanese company's own database"""),
        note("The database: data/factory.db, built by scripts/make_data.py (make data). The fiscal year (年度) runs "
             "April to March."),
        # 17
        h2("Benchmark: every configuration on the factory test"),
        chart("fig_benchmark"),
        callout("gpt-oss-120b + glossary + guardrail answered 98.6% automatically and correctly (98.3%–99.1% over 3 "
                "runs), 1 wrong answer in 351 (0.3%), 1.1% to an analyst. The untrained 27B can't automate "
                "anything at the 1% limit. The fine-tuned 27B is as accurate as gpt-oss-120b (97.7% vs 98.6%) but "
                "automates less, 88.0%: it needs all 3 samples to agree more often. Claude Haiku 5.5 automates "
                "24.5%: only answers all 3 of its samples agree on stay under the 1% limit, and they agree on a "
                "quarter of the questions."),
        p(["Live in W&B: ", wr.Link("the benchmark's workspace view", VIEWS["deploy"]), ": the factory "
           "evaluation runs side by side, grouped by configuration (business outcome, the guardrail, latency and "
           "errors)."]),
        note("Claude Haiku 5.5 is scored with the answer contained (the right columns among its columns): it adds "
             "columns to most answers, and with exact columns it automates 0.0%, with or without the glossary. "
             "gpt-oss-120b and the fine-tuned 27B automate the same under both rules, run by run."),
        # 18
        h2("A fine-tuned 27B matches gpt-oss-120b at a quarter of the size; Claude Haiku 5.5 trails both"),
        chart("fig_factory_runs"),
        md("""- **A tie:** 97.7% vs 98.6%. Over the 3 runs, the fine-tuned 27B was right on 5 answers gpt-oss got wrong, and gpt-oss on 8 the 27B got wrong: p = 0.58
- **Claude Haiku 5.5 trails both:** 80.1% (84.6%, 80.3% and 75.2% by run), p < 0.0001 against each. With exact columns it scores 2.8%: it adds columns to most answers (row counts, first and last dates, IDs). Part of the gap is how its samples are scored: by each one's last query, and Haiku checks its work after answering, so in 18.2% of its samples a right answer was followed by a check, and the check was scored. The SQL its answers state is right in 95.1% of samples
- **On databases it never saw:** the fine-tuned 27B is ahead on Spider (+6.8 points, p < 0.0001) and level on manufacturing and BIRD (+3.0 and +1.6, p = 0.20 and 0.29)
- **A quarter of the size, not of the cost:** 27B vs 117B parameters, but a dense 27B computes with all 27B for every token, where gpt-oss-120b, a mixture-of-experts (MoE) model, uses only 5.1B of its 117B: 10× the price per question at W&B Inference rates (Part 3)
- **What fine-tuning added:** the same 27B untrained scores 86.0% and can't automate at the 1% limit; fine-tuned, 97.7% and 88.0%. Thinking on doesn't help the untrained 27B: 81.2% in one run, so the LoRA is trained and served without it"""),
        note("p: a paired test on the same questions, runs pooled (src/ja_sql/stats.py). Unseen databases: lenient "
             "scoring, one run each. Claude Haiku 5.5: the answer contained (scripts/rescore_lenient.py); the SQL its "
             "answers state, re-scored from the Weave traces (scripts/rescore_stated.py)."),
        # 19
        h2("Unseen real databases: the fine-tuned 27B beats gpt-oss-120b on Spider, level on the other two; "
           "Claude Haiku 5.5 trails both"),
        chart("fig_unseen"),
        md("""- **The three tests:** Spider (981 questions, in Japanese written by people: MultiSpider), BIRD (1,480 questions in our machine translation; larger databases with messier values than Spider's) and manufacturing (560 questions on two BIRD databases kept out of training)
- **The fine-tuned 27B vs gpt-oss-120b (paired, lenient):** manufacturing +3.0 points (p = 0.20): a tie · Spider +6.8 points (p < 0.0001): the 27B ahead · BIRD +1.6 points (p = 0.29): a tie
- **What fine-tuning added:** against the same 27B untrained, +12.7, +19.2 and +7.0 points (p < 0.0001 on each)
- **Claude Haiku 5.5 (lenient):** 39.6% on manufacturing, 49.3% on Spider, 41.1% on BIRD: behind gpt-oss-120b and the fine-tuned 27B on each (paired, p < 0.0001), and behind even the untrained 27B on Spider and BIRD (p < 0.0001). The same habits as on the factory test: more than asked (the top 5 for "the most", a breakdown for a total), and checks after answering
- **BIRD's 43 flagged translations,** scored on their own (the questions the translation checks flag, left out of BIRD above): every model scores lower than on the clean questions. Fine-tuned 27B 27.9%, gpt-oss-120b 32.6%, Claude Haiku 5.5 32.6%, untrained 27B 44.2%; fine-tuned vs gpt-oss p = 0.77, too few questions to tell them apart
- **One overlap with the training data:** BIRD's formula_1 database (170 of its 1,480 questions) is also in Spider's training data (64 examples). Without it BIRD gives the same answer: +1.5 points against gpt-oss-120b (p = 0.34), +7.6 against the untrained 27B (p < 0.0001)
- **Why lenient scoring:** strict scoring counts extra columns as wrong. The fine-tuned 27B learned the benchmarks' answer format; gpt-oss, Claude Haiku 5.5 and the untrained 27B didn't. Strict, on manufacturing, gpt-oss scores 30.4%, Claude Haiku 5.5 7.9% and the fine-tuned 27B 52.9%; lenient (the gold rows appear in the answer), 50.7%, 39.6% and 53.8%. Lenient is the fair comparison, so the results above use it"""),
        callout("Fine-tuned on Spider's and BIRD's training questions in Japanese, the 27B gains 7 to 19 points on "
                "every database it never saw, and beats gpt-oss-120b, 4× its size, on the Spider test; on the "
                "other two they're level. Claude Haiku 5.5 "
                "trails both on all three."),
        note("One run per model per database (t0). p: a paired test on the same questions (src/ja_sql/stats.py). "
             "Lenient = the answer's columns, in some order, reproduce the gold rows exactly (scripts/rescore_lenient.py). "
             "BIRD is machine-translated."),
        # added: comparing evaluations in Weave, only on the same test, and the comparison page's measures for the two
        # models (fig_compare), drawn from the same results
        h2("Comparing evaluations in Weave: only on the same test"),
        md("Weave's comparison page puts evaluations side by side, so it compares models only when they ran the "
           "same test with the same settings. On two different tests, the gap is the tests', not the models'."),
        p(""),
        chart("fig_compare"),
        p(["Live in Weave: ", wr.Link("the factory test", compare_page(COMPARE_EVALS["factory"])), " and ",
           wr.Link("the Spider test", compare_page(COMPARE_EVALS["spider"])),
           ", gpt-oss-120b against the fine-tuned 27B and Claude Haiku 5.5 with Weave's own charts."]),
        md("""- **Accuracy:** on the factory test, gpt-oss-120b 99.1% and the fine-tuned 27B 95.7% in this run (98.6% vs 97.7% over 3 runs: a tie). On the Spider test, Weave's score (exact columns) puts the fine-tuned 27B 21.3 points ahead; with the answer contained, 6.8 points. Most of that gap is the benchmark's answer format, which the 27B was trained on. Claude Haiku 5.5: 2.6% with exact columns and 84.6% with the answer contained on the factory test; 17.3% and 49.3% on the Spider test
- **Grounded** (every number an answer states is in its query result): on the factory test, gpt-oss-120b 98.3%, the fine-tuned 27B 100% and Claude Haiku 5.5 69.2%; on the Spider test, 84.3%, 87.3% and 64.3%. Most of Haiku's misses are quarter questions (32 of its 36 ungrounded factory answers). Weave's page shows 42.7% for gpt-oss-120b and 26.5% for Claude Haiku 5.5 on the factory test: the first version of the check read the dates in their answers (2024-04-01 から 2025-03-31) as numbers. The check is fixed, and the answers logged in Weave are re-scored
- **Tokens and time:** gpt-oss-120b uses 24% more tokens a question on the factory test (17.8k vs 14.4k) and takes 9.9 s against 4.5 s; Claude Haiku 5.5, 30.2k tokens and 8.8 s. Fewer tokens don't make the fine-tuned 27B cheaper: a dense 27B costs more a token (Part 3)"""),
        note("Run 1 (t0) of each, glossary on, 3 samples a question. Answer contained: scripts/rescore_lenient.py. "
             "Grounded: every number an answer states is in its query result, years and 1 to 12 aside (answer_grounded "
             "in src/ja_sql/scorers.py), re-scored by scripts/rescore_grounded.py; the 2 gpt-oss answers still flagged "
             "state figures the final query didn't return (a rate's two counts, a ratio worked out in the answer). "
             "Tokens: input and output, all 3 samples; Claude Haiku 5.5's include the lines Claude Code adds to the "
             "system prompt. Weave's Cost column prices tokens from its own table, not W&B "
             "Inference's list prices, so its dollars differ from Part 3's."),
        # 20
        h2("Safe automation: gpt-oss-120b automates more in two of three runs; Claude Haiku 5.5, a quarter"),
        chart("fig_safe_runs"),
        md("""- **Why the fine-tuned 27B automates less:** the 1% limit decides how much agreement an answer needs. gpt-oss-120b's 2-of-3 majorities were wrong 3 times in 57, and the guardrail blocked 2 of those (misread quarters), so it can answer on a majority. The fine-tuned 27B's were wrong 7 times in 39 in runs 1 and 2, so there it answers only when all 3 samples agree and sends every split to an analyst. In run 3 none were wrong, and it automated 100%
- **Why Claude Haiku 5.5 automates 24.5%:** its 2-of-3 majorities were wrong 21 times in 160, far over the 1% limit, so it answers only when all 3 samples agree: 87 of 351 answers, 1 of them wrong. The other three quarters go to an analyst
- **The targeted examples work:** 42 training examples where the measure named decides the table (不良数 defects, not 停止分 downtime). On 27 new phrasings the fine-tuned 27B scores 100% in all 3 runs
- **Next:** read the 58 split answers in Weave, the questions the 27B finds ambiguous, and add training examples for them"""),
        note("117 factory questions × 3 runs; the threshold is chosen per run on the same questions. Probe: "
             "data/factory_probe.jsonl. Claude Haiku 5.5: the answer contained."),
        # 21
        h2("The glossary is the biggest lever"),
        chart("fig_glossary"),
        md("""- **gpt-oss-120b:** 82.1% → 99.1% (p < 0.0001); 年度 57% → 100% and 四半期 75% → 100%
- **Claude Haiku 5.5 (answer contained):** 65.8% → 84.6% (p = 0.0003); 年度 43% → 100%. Its 四半期 bars barely move (42% → 53%): only 6 of its 63 quarter misses over 3 runs have the wrong period. Those questions ask for downtime by cause, and it often answers with one total, or ends on a check query, the one scored"""),
        note("Glossary: 6 lines in the system prompt (年度, halves, quarters, 令和, calendar year, rates). Each model "
             "ran once without it, so each row compares first runs."),
        # 22
        h2("What the guardrail did"),
        chart("fig_guard_effect"),
        note("Totals over these configurations' factory runs that meet the 1% limit. Without the glossary gpt-oss and "
             "Claude Haiku 5.5 misread periods, and the guardrail is what makes them safe (0.0% → 47.9% and 0.0% → "
             "14.5%: it blocked 2 and 3 wrong answers all 3 samples agreed on). With the glossary it still blocked 2 "
             "wrong gpt-oss answers (misread quarters), which lets gpt-oss answer on a 2-of-3 majority: 91.7% → 98.6%. "
             "For the fine-tuned 27B it had nothing to block (88.0% either way): it stays on as the safety net. Nor for "
             "Claude Haiku 5.5 with the glossary (24.5% either way, answer contained): its one wrong answer that all 3 "
             "samples agreed on "
             "wasn't a period error."),
        # added: the signals on live traffic, and what the traffic of Dec 14 showed against the truth (every number
        # checked in check()); the signals table (signals_table()) is logged with the figures but not shown: the user
        # took it and its intro out in W&B's editor (Dec 14), and the "What no judge caught" bullet (Dec 15; its smoke-run
        # numbers stay checked for the logged table)
        h2("Signals on live traffic: what's scored, and when someone looks"),
        p(["Live in Weave: ", wr.Link("the Signals tab", SIGNALS_URL), " (Agents → Signals; pick a time range that "
           "includes Dec 14, 2026)."]),
        md("""- **Every turn scored:** 32 questions, the 30 traffic questions and 2 planted ones whose answer isn't in the data, each its own turn; all 3 signals scored all 32. The signals are made in code (setup_monitors.py), and signals_check.py checks every verdict against the truth: the answer key and the agent's own escalation flag
- **A hand-off rate needs its policy:** the traffic answered only when all 3 samples agreed, so 9 of the 30 traffic questions went to an analyst, under that policy's gate (30.8%, from the factory test's 17.1%). Replayed at the 2-of-3 majority gpt-oss-120b answers on in the benchmark, the same answers hand off 1 of 30, and all 8 extra hand-offs had the right answer"""),
        note("Traffic: scripts/simulate_traffic.py, gpt-oss-120b + glossary + guardrail on W&B Inference, Dec 14, 2026; "
             "the truth: scripts/signals_check.py (results/signals_check.json). Gates: 2 standard errors above the "
             "factory test's rate at the same policy, as for the Automations. A signal scores only turns that end "
             "after it exists."),

        # 23
        # Part 3: the AI cost per question (26), why choose the fine-tuned 27B anyway, and the two models on GPUs of
        # their own
        *part("Part 3: Business and cost"),
        # 26
        h2("AI cost: per token, at list prices"),
        chart("fig_cost"),
        md("""- **gpt-oss-120b with the glossary and guardrail:** $0.00082 a question (all 3 samples), $0.82 a month for this customer's 1,000 questions: **the cheapest**
- **The fine-tuned 27B:** $0.0081 a question, 10× gpt-oss-120b: a LoRA is billed at its base model's price (Qwen3.8-27B's)
- **Why gpt-oss-120b costs less:** it's a mixture-of-experts (MoE) model. Most of its 117B parameters sit in 128 experts in each layer, and each token runs through only 4 of them: 5.1B parameters a token, where the dense 27B runs all 27B for every token. So a token takes about a fifth of the compute, and W&B Inference prices its input tokens 13× lower and its output tokens 18× lower
- **Claude Haiku 5.5:** $0.0041 a question at Anthropic's list price, 5× gpt-oss-120b and half the fine-tuned 27B: it reads 28.0k tokens a question, more than either open model
- **Whichever model, the AI is a rounding error:** under $10 a month, against ¥3,000,000 of analyst time (the cost analysis, in the appendix)"""),
        note("W&B Inference list prices (prices.json, from the Forge pricing page): gpt-oss-120b $0.03 / $0.17 per 1M "
             "input / output tokens, Qwen3.8-27B $0.40 / $3.00. Tokens measured on the factory test: 3 samples a "
             "question, mean of 3 runs. Claude Haiku 5.5: Anthropic's API list price, $0.10 / $0.50 (prompts up to "
             "100K tokens), every token at that price; it ran on a Claude Code login, so nothing was billed per token."),
        # added: the case for the fine-tuned 27B, against gpt-oss-120b (every number checked in check())
        h2("Why the fine-tuned 27B has potential for customers with limited compute"),
        chart("fig_case"),
        md("""- **More accurate on databases it never saw:** ahead on Spider by 6.8 points (76.0% vs 69.2%, p < 0.0001) and level on BIRD and manufacturing; fine-tuning adds 7 to 19 points to the same 27B. Ahead of Claude Haiku 5.5 on all three (p < 0.0001)
- **Answers in the shape asked for:** it returns the columns the question asks for, where gpt-oss-120b and Claude Haiku 5.5 add columns a dashboard or report would have to strip. Strict accuracy (exact columns): 52.9% vs 30.4% on manufacturing, 75.5% vs 54.2% on Spider, 52.7% vs 36.6% on BIRD; Claude Haiku 5.5, 7.9%, 17.3% and 10.0%
- **Twice as fast:** a factory question takes 4.1 s (median, 3 samples in parallel) against 7.9 s, and 8.5 s for Claude Haiku 5.5. It doesn't reason before each step (0.9k output tokens a question against 2.0k and 2.6k), and on W&B Inference gpt-oss-120b's tool calls come back unparsed 1.5 times a question, each costing another call
- **Runs on one NVIDIA L40:** in 8 bits its weights are 31 GB, so one L40 (48 GB) holds them: $2.65 an hour on CoreWeave, $1,935 a month. gpt-oss-120b's 65 GB need an A100 80 GB: $4.24 an hour, $3,095 a month. On-prem, the cards to buy are an RTX PRO 5000 48 GB (¥1.39M in Japan) against an RTX PRO 6000 Max-Q 96 GB (¥2.50M) (next slide). Billed per token on W&B Inference it's the other way round: gpt-oss-120b costs a tenth as much per question (the AI cost section)
- **Yours to improve:** a LoRA Artifact with lineage, retrained on the customer's own questions as new mistakes show up: its 42 targeted examples cover the probe's 27 new phrasings (100% in all 3 runs), and its 58 split answers are the next round. gpt-oss-120b and Claude Haiku 5.5 as used here are off the shelf: only their prompts can change"""),
        callout("The fine-tuned 27B has potential for customers with limited compute: one L40 runs it where "
                "gpt-oss-120b needs an A100 80 GB, and Claude Haiku 5.5 can't run on your own GPUs at all; it answers "
                "as accurately as gpt-oss-120b (97.7% vs 98.6%), ahead of Claude Haiku 5.5 (80.1%), and twice as "
                "fast; and it improves with the customer's data. What it still needs: to automate as much as "
                "gpt-oss-120b (88.0% vs 98.6%), by training on its split answers, and an evaluation of its 8-bit "
                "weights."),
        note("Strict accuracy: one run per database. Speed and tokens: the factory test, 3 runs, 3 samples a question. "
             "Prices: W&B Inference (prices.json); a GPU all month (730 h) at CoreWeave's single-GPU inference price "
             "(prices_gpu.json, checked Dec 14, 2026). On a GPU of its own the LoRA is merged into the 27B's weights, "
             "stored in 8 bits: a step this project didn't evaluate. Claude Haiku 5.5 has no GPU price: its weights "
             "aren't released."),
        # added: the two models on their own GPUs, CoreWeave or on-prem (prices_gpu.json; every number checked in
        # check())
        h2("Running it on your own GPUs: CoreWeave or on-prem"),
        md("""- **On CoreWeave, the fine-tuned 27B is 1.6× cheaper:** a GPU all month (730 h) costs $1,935 (an L40 48 GB, $2.65 an hour) against $3,095 for gpt-oss-120b (an A100 80 GB, $4.24 an hour)
- **On-prem, 1.8× cheaper:** the card that holds it costs ¥1,388,000 in Japan (an RTX PRO 5000 48 GB) against ¥2,498,000 for gpt-oss-120b's (an RTX PRO 6000 Max-Q 96 GB), tax included
- **Claude Haiku 5.5 has no own-GPU option:** its weights aren't released, so it runs only as a service (Anthropic's API and its cloud partners); where the data must stay on-prem, it isn't an option
- **Why: half the memory:** in 8 bits the 27B's weights are 31 GB, so a 48 GB GPU holds them with room for its context; gpt-oss-120b's are 65 GB. In 16 bits (56 GB) the 27B would need the same class of GPU: the saving rests on 8-bit weights, which this project didn't evaluate
- **What a company can buy:** RTX PRO workstation cards sell in ordinary shops in Japan and the US; server cards such as the L40S and H100 are sold by quote. The memory shortage has raised prices (the RTX PRO 6000's list price is up 87% since launch) and pushed lead times past 26 weeks. A gaming RTX 5090 is no shortcut: its 32 GB is too small, and NVIDIA's GeForce license excludes datacenter use. A DGX Spark desktop (128 GB, ¥1.55M) holds either model, but its slower memory suits gpt-oss-120b, which reads 5.1B parameters a token, better than the dense 27B
- **At this volume, pay per token:** 1,000 questions a month is one every 44 minutes, so either model's GPU would sit idle almost all the time; on W&B Inference the month costs $0.82 with gpt-oss-120b and $8.12 with the fine-tuned 27B ($4.08 with Claude Haiku 5.5 on Anthropic's API), less than any GPU, rented or bought. Own GPUs pay off when data can't leave the company or the GPU stays busy. With one 48 GB GPU only the 27B fits; with an 80 GB GPU and steady traffic, gpt-oss-120b's 5.1B active parameters serve more questions an hour"""),
        note("CoreWeave: single-GPU inference prices from coreweave.com/pricing (offered to its inference platform's "
             "customers), checked Dec 14, 2026; a month is 730 h. On-prem: the lowest prices on kakaku.com, tax "
             "included, checked Dec 14, 2026: the card alone, without the server, power or upkeep. The 72 GB RTX PRO "
             "5000 (¥1.80M, out of stock) would also hold gpt-oss-120b, more tightly (1.3×); US street prices give 1.8 "
             "to 2.5×. Weights: Hugging Face file sizes (Qwen's own 8-bit release of Qwen3.8-27B; gpt-oss-120b as "
             "released, in 4 bits). GPU prices and sizes: prices_gpu.json. W&B Inference: the factory test's measured "
             "cost, as in the AI cost section."),

        # added: design decisions: the bets this project made and what each bought (every number is one Parts 1 to 3
        # state, checked in check())
        *part("Design decisions", "The bets this project made, and what each one bought"),
        h2("The bets: what we decided, and what each one bought"),
        md("""- **Score by running the SQL, not by asking a model:** text-to-SQL has an answer key, so every evaluation re-runs the answer's SQL and the gold SQL and compares the rows
- **Fix the cheapest thing first:** six lines of business-calendar rules in the prompt took gpt-oss-120b from 57% to 100% on 年度 questions, and from 82.1% to 99.1% overall: the project's biggest lever. Claude Haiku 5.5 too: 43% to 100% on 年度, 65.8% to 84.6% overall
- **Escalate instead of guessing:** an answer goes out only when its 3 samples agree; otherwise an analyst gets the question. With the glossary and the guardrail, gpt-oss-120b goes from 0.0% to 98.6% answered automatically and correctly, with 1 wrong answer in 351. It keeps a weaker model safe too: Claude Haiku 5.5, right on 80.1% of the questions, also sends 1 wrong answer in 351, as it escalates three quarters of them
- **A rule where a rule will do:** the 年度 guardrail is code, not a model, so it costs nothing per call. It blocked the 2 wrong answers gpt-oss-120b's 2-of-3 majorities would have sent, which is what lets it answer on a majority: 91.7% → 98.6%
- **Tools, not a schema in the prompt:** three read-only tools (list_tables, get_schema, run_sql), so the same agent serves any database and any model; Claude Haiku 5.5 got the same three over MCP
- **Hold a closed model to the same setup:** Claude Haiku 5.5 ran with the same prompt, tools, vote and scorers, so the comparison is like for like. It trails both open models here (80.1% on the factory test, answer contained), mostly from habits our agent wasn't built for: extra columns, and checks after answering. A closed model needs a prompt of its own, and it can't run on-prem
- **Fine-tune a quarter-size model for customers with limited compute:** the fine-tuned 27B ties gpt-oss-120b on the factory test (97.7% vs 98.6%, p = 0.58) and leads on the Spider test (76.0% vs 69.2%), on one 48 GB GPU instead of an 80 GB one; Claude Haiku 5.5 trails it on both (80.1% and 49.3%). It automates less (88.0% vs 98.6%), so it is in the registry as `candidate` until it closes that gap
- **Decide in yen:** the threshold is the most automation that keeps wrong answers under the customer's 1% limit, because a wrong number in a report (assumed ¥50,000) costs far more than an analyst's 30 minutes (¥3,000): when unsure, escalate. ¥2.82M a month saved"""),
        callout("The pattern: an answer key for everything that can have one, the cheapest fix first, and an analyst "
                "wherever the numbers can't vouch for the answer."),

        # 28
        # Part 4: the CoreWeave tools used and where, then Forge's benefits here (30)
        *part("Part 4: Benefits of CoreWeave Forge"),
        # added: every CoreWeave tool this project used, how, and where in the code and the report (the user took the
        # Automations line out in W&B's editor, Dec 15; setup_alerts.py still makes them)
        h2("CoreWeave tools we used, and where"),
        md("""- **Serverless Inference (W&B Inference):** every open-model call in this report: the agent's 3 samples a question from gpt-oss-120b and Qwen3.8-27B, the fine-tuned LoRA called by its W&B Artifact name, and the LLM judges. *Where:* `src/ja_sql/models.py` (the models), `src/ja_sql/agent.py` (the client), `scripts/run_eval.py`; Parts 2 and 3
- **Serverless SFT, through OpenPipe ART:** the LoRA fine-tune of Qwen3.8-27B on sft-mix-v3.1, one job. *Where:* `scripts/train_sft_serverless.py`; Part 1
- **W&B runs:** every evaluation (summary metrics and a per-question table), the training run, the lenient re-scoring, the paired comparisons, and the run that holds this report's figures. *Where:* `run_eval.py`, `rescore_lenient.py`, `compare.py`; Parts 1 and 2
- **Artifacts and lineage:** the training data, the test sets, the logged results and the LoRA, which Serverless SFT stores in CoreWeave's US region; the lineage runs from the training data to the training run, the LoRA and the evaluations that loaded it. *Where:* `log_data.py`, `build_mix.py`, `extend_mix.py`, `log_results.py`; the appendix
- **Registry:** the fine-tuned LoRA in the organization's Model registry as `candidate` (for customers with limited compute, once it automates as much as gpt-oss-120b), and its training data, the unseen-database tests and the probe in the Dataset registry; each entry links to the project's version, lineage included. *Where:* `link_registry.py`
- **Reports and custom charts:** this report, built in code; every figure is a Vega-Lite custom chart over a table logged to a W&B run. *Where:* `build_deck_report.py`, `report_figures.py`
- **Saved workspace views:** the benchmark and the training run. *Where:* `setup_workspaces.py`; the training run's view is linked in Part 1
- **W&B MCP server:** Claude Code reads the runs and traces through the hosted server. *Where:* `.mcp.json`; `mcp_loop.py` replays the questions, with the answers in `docs/mcp_loop_output.txt`
- **Weave:** traces of every agent step (the Agents view) and the agent as a weave.Model (`agent.py`); evaluations with custom scorers (`run_eval.py`, `scorers.py`), Claude Haiku 5.5's included (`claude_code_agent.py`); the 年度 guardrail as a scorer (`calendar_guard.py`); three Signals and a Monitor, LLM judges on live traffic (`setup_monitors.py`, `simulate_traffic.py`, `signals_check.py`); the test questions as a Weave Dataset (`log_data.py`); analysts' feedback on answers (`app/console.py`)"""),
        # 30: Forge's own claims (product page, launch blog) with this project's evidence; the loop first, as Forge
        # leads with it
        h2("How this project captured the benefits of CoreWeave Forge"),
        md("""- **One connected loop:** run, observe, curate, improve and evaluate on one platform, under one account, instead of a hand-off between tools at every stage. *Here:* all five ran on Forge under one API key: run on Serverless Inference, observe every agent step in Weave, curate the training data and test sets as versioned Artifacts, improve Qwen3.8-27B on Serverless SFT, evaluate every model in Weave Evaluations; the lineage links the training data to the LoRA and the evaluations that loaded it.
- **Confidence on your own workload:** evaluate before shipping and keep checking while it runs. *Here:* before shipping, the factory test, a probe of new phrasings and 3 unseen databases, with paired tests to decide and 7 Automations watching new evaluation runs for regressions; while it runs, three Signals score every live turn in Weave (all 32 on Dec 14), a Monitor reviews every answer with the rows behind it, and the 年度 guardrail checks the dates of every 年度 answer before it goes out.
- **Production behavior feeds the next version:** flagged traces become training data and release-gate evaluations. *Here:* a repeated mistake seen in the evaluation rows (summing downtime for defects) became 42 targeted training examples and a probe of 27 new phrasings that checks it.
- **Open to any model, framework and cloud:** connect workloads wherever they run, keep assets portable. *Here:* open-weight models (Qwen3.8-27B, gpt-oss-120b), trained on Serverless SFT and served on W&B Inference, all tracked in Forge; the LoRA is a plain PEFT file in a W&B Artifact, so it isn't tied to one server. A closed model, Claude Haiku 5.5, ran through Claude Code with the same prompt and tools, traced in the same Weave project.
- **GPU management isn't required:** managed fine-tuning and inference leave no GPUs to choose, no drivers and no training or serving stack to run, so any AI engineer, or a developer moving into AI, can train and serve a model with Python and an API key. *Here:* one script (train_sft_serverless.py) submitted the training data and got back a W&B run and a LoRA Artifact; the LoRA was then called by its name through the same API as every other model, with no deployment step."""),
        note("Benefits paraphrased from coreweave.com/products/coreweave-forge, the launch blog and press release (Sept 30, "
             "2026); the last one is this project's experience. My first W&B project, built and benchmarked for this demo "
             "(not run in production)."),

        # 32
        # Final remarks: next steps (34), then the closing slide (35)
        # the project in three sentences, under the part's title (its numbers are checked where the report states them)
        *part("Final Remarks",
              "This report builds a text-to-SQL agent that answers Japanese questions about a manufacturer's database, "
              "and runs, fine-tunes and evaluates it on CoreWeave Forge: W&B Inference, Serverless SFT and Weave. With "
              "the glossary, a 3-sample vote and the 年度 guardrail, gpt-oss-120b answers 98.6% of the factory test "
              "automatically and correctly, with 1 wrong answer in 351, and Qwen3.8-27B fine-tuned with Serverless SFT "
              "ties it on accuracy at a quarter of the size (97.7% vs 98.6%). The AI costs under $10 a month against "
              "¥3,000,000 of analyst time, and Weave's Signals score every live turn, so the answers they flag can "
              "become the next round of training data and tests."),
        # 34
        # the user cut it to these four in W&B's editor (Dec 15)
        h2("What we'd do next"),
        md("""- **Choose thresholds on other questions:** choose on run 1, report on runs 2 and 3
- **A cheaper fine-tuned model:** the same data on a 3B-active model (Qwen3.6-35B-A3B, also on Serverless SFT), to bring the cost per question near gpt-oss-120b's
- **Production:** for a customer with limited compute, the fine-tuned 27B on one L40 (an RTX PRO 5000 on-prem), once its 8-bit weights pass the same evaluation; billed per token, gpt-oss-120b on Serverless Inference. Either way, the glossary and the guardrail on every answer, Agent Lens scoring live traffic, corrected escalations back into training data
- **Scale:** Serverless SFT for the next models; on a customer's own GPUs, the same training multi-node on SUNK"""),
        # 35
        *part("Thank you!"),
        p("Ronan Takizawa"),
        p("W&B Demo Project"),

        # The appendix in the report's own order: the agent (its three tools; tracing in Weave), the fine-tune (where the
        # data comes from, fig_data_sources; what the training run records, with one training row; how fine-tuning learns;
        # how the loss changes the model), the evaluations (how an answer is scored, SCORING_RULES), the cost analysis, then
        # the libraries behind the report (the versions in requirements.lock). Five sections stay collapsed, as laid out in
        # W&B's editor: their blocks sit inside the heading.
        *part("Appendix"),
        h2("The agent's three tools"),
        md("""- **list_tables():** no arguments; returns the database's table names
- **get_schema(table):** the table's CREATE statement and 3 sample rows, so the model sees the columns and what the values look like (date formats, category labels). A name that doesn't exist returns an error that points back to list_tables
- **run_sql(sql):** runs a SELECT read-only (the file opens read-only and SQLite refuses anything but reads), stopped after 10 s; returns the columns, at most 20 rows and the row count (counted up to 200). An SQL error comes back as text, so the model can fix its query and try again
- **Nothing else:** the prompt holds no schema, so the model looks everything up through these three. The same three serve every model (Claude Haiku 5.5 got them over MCP) and appear in every training example"""),
        note("Defined in src/ja_sql/agent.py (TOOLS, execute_tool); run_sql's guard is src/ja_sql/sqlcheck.py."),
        # added: the factory database's tables, drawn from data/factory.db itself (every claim checked in check())
        h2("The factory database's tables"),
        p("The five tables behind the factory test and the live demo, as the agent finds them through get_schema: each "
          "box is a table with its columns, their types and its keys; each arrow runs from a table to the one whose key "
          "it holds, the join a question makes."),
        chart("fig_schema"),
        md("""- **Two tables of records, three of names:** `生産実績` holds the day's production, 3 records a day by plant and product, and `停止記録` every machine stop (about 60% of days have one); `工場`, `製品` and `設備` hold the names questions use (名古屋工場, 電子部品, プレス機)
- **Questions join along the arrows:** defects for a product category join `生産実績` to `製品` on `製品ID`; downtime at a plant takes two joins, `停止記録` to `設備` on `設備ID`, then `設備` to `工場` on `工場ID`, because a stop records its machine, not its plant
- **Dates are text:** `生産日` and `停止日` hold 'YYYY-MM-DD' strings, so a period is a range of strings: 2025年度 is `BETWEEN '2025-04-01' AND '2026-03-31'`, the range the 年度 guardrail checks
- **Rates are computed, not stored:** a defect rate (不良率) is `SUM(不良数) * 1.0 / SUM(生産数)`; the `* 1.0` matters, because SQLite divides two whole numbers as whole numbers (0)
- **Training never sees these names:** the logistics database the model trains on has the same five tables under other names: `倉庫` (warehouses), `商品` (goods), `出荷実績` (shipments), `配送車` (delivery vehicles) and `遅延記録` (delays)"""),
        # added: tracing in Weave, one question end to end (every number checked in check())
        h2("Tracing in Weave: one question, end to end", collapsed_blocks=[
            p("Weave traces every question the agent answers, in evaluations and in production: the agent's call, each "
              "model call (the messages in, the tool calls or the answer out, the tokens), each tool call (the SQL in, the "
              "rows or the error out), then the scorers. In production each question is also a turn of agent "
              "ja-sql-analyst in Weave's Agents view, which the Signals score (Part 2)."),
            md("""- **All of one evaluation traced:** the fine-tuned 27B's first run of the factory test: 117 questions, 1,777 model calls and 1,426 tool calls, each with its inputs and outputs, and every answer's scores
- **An error and its fix in one trace:** for 「2023年度の金属部品の不良数は合計でいくつ？」, one of the 3 samples put the product category on the wrong table (no such column: u.製品区分). The error came back as the tool's output, the sample's next query fixed the column, and all 3 samples agreed on the right answer. 16 of the 1,426 tool calls returned an error; no answer was lost to an API error
- **Errors are counted, too:** every evaluation records each answer's tool and API errors (run_eval.py), and the Signals count failed turns"""),
            p(["Live in Weave: ", wr.Link("this question's trace", TRACE_URL), ", ", wr.Link("the whole evaluation", EVAL_URL),
               " and ", wr.Link("the Agents view", AGENTS_URL), "."]),
            note("The evaluation's trace holds the agent's calls, its OpenAI-compatible chat calls to W&B Inference "
                 "(openai.chat.completions.create), the read-only tools (execute_tool) and the scorers; production turns add "
                 "Weave's agent spans (src/ja_sql/agent.py). Counts: results/sft-qwen38-27b-glossary-n3_t0.jsonl, which "
                 "match the trace's calls.")]),
        h2("Where the training and test data come from"),
        chart("fig_data_sources"),
        md("""- **Synthetic, generated by our code:** the fiscal-calendar (166 examples, each × 5) and targeted (42 × 5) examples, 1,040 of the 15,933 training examples (6.5%): our invented logistics database, with template questions and their SQL. The factory test (117 questions) is synthetic too, on our invented manufacturer's database, which no training example uses
- **Public, Japanese by people:** Spider's public databases, with questions and SQL written by people and MultiSpider's human Japanese: Spider's training examples and the 981-question Spider test
- **Public, our machine translation:** BIRD's public databases, with questions and SQL written by people, translated into Japanese with Qingqiu-MT-9B: BIRD's training examples and three tests: the BIRD test (1,480 questions), manufacturing (560, on two BIRD databases kept out of training) and the 43 BIRD test questions whose translations the checks flagged
- **Every training example is a scripted episode:** list_tables, get_schema, run_sql with the correct SQL, then an answer, written by our code with the real tool outputs. A model wrote none of it except BIRD's translated questions"""),
        note("Counts from results/mix_v3_stats.json, data/sft_measure_v31.jsonl and the test sets in data/ "
             "(report_figures.data_sources). × 5: the training data holds each of those examples 5 times. "
             "The Spider and BIRD tests come from each benchmark's public evaluation set, whose databases its "
             "training questions don't use."),
        h2("What the training run records", collapsed_blocks=[
            p(["Live in W&B: ", wr.Link("the LoRA's lineage", LORA_LINEAGE), " opens W&B's lineage graph end to end: the "
               "training data, the Serverless SFT run that used it, the LoRA it produced and the evaluation runs that "
               "loaded it. ", wr.Link("The training data's lineage", LINEAGE), " shows the datasets it was built from. "
               "Click a node to open that artifact or run."]),
            *training_example(),
            note("The row: the first 年度 calendar row of the Artifact sft-mix-v3.1 whose final query has at most 150 "
                 "characters (report_figures.training_example). Tool calls are written name(argument), tool results cut at "
                 "120 characters; English glosses are ours. Row count from results/mix_v3_stats.json and "
                 "data/sft_measure_v31.jsonl.")]),
        # added: how fine-tuning learns, on the training row the appendix shows (training_example() checks the quoted
        # parts against the row), then how the loss changes the model (every number checked in check())
        h2("How fine-tuning learns: one example, token by token", collapsed_blocks=[
            p("Training shows the model a correct conversation and asks, token by token (a word or a piece of one), what "
              "comes next. Each wrong guess nudges the LoRA's weights, so the right token is more likely next time."),
            md(f"""**The example** (the training row in the appendix): the question 「{EXAMPLE_Q}」 ("{GLOSS[EXAMPLE_Q]}") and the final query the model learns to write, shortened: `{EXAMPLE_SQL}`

**Three positions in it, illustrated:**

- After `…SELECT` the next token is `SUM`. The model gives SUM 90%: a small error, −log 0.9 ≈ 0.1
- After `…BETWEEN '` it's `2025-04`. Reading 年度 as the calendar year, the model bets on 2025-01 and gives 2025-04 only 5%: a big error, −log 0.05 ≈ 3.0
- After `…BETWEEN '2025-04-01' AND '` it's `2026-03`. The model gives it 60%: right, but unsure, −log 0.6 ≈ 0.5

**How the guesses are scored:**

- **Teacher forcing:** after a wrong guess, training goes on from the correct text, not from the guess, so every position is a small test of its own
- **Only the assistant's tokens count:** its tool calls and its answer; the system prompt, the question and the tool results are context. In this run that's about 1 token in 5: 4.5M of the 23.6M
- **The loss:** at each position the model gives every token in its vocabulary a probability, and the error is −log of the one it gave the right token (cross-entropy). Each step averages the errors over its batch of 4 conversations into one number, the loss: 0.244 at the start of this run, 0.014 at the end
- **Exact text, not a similarity score:** no BLEU, and the SQL isn't run: another table alias, or >= instead of BETWEEN, counts as an error even when the query would return the same rows"""),
            note("Illustrative: the probabilities are made up, and real tokens are smaller pieces (2025-04 is several). The "
                 "question's gloss is ours. Tokens and loss: the training run's per-step history (report_figures."
                 "training_run(), results/training_run.json); the loss is the mean of the first 10 and the last 100 steps.")]),
        h2("How the loss changes the model", collapsed_blocks=[
            md("""1. **Gradients:** backpropagation works out, for every trainable weight, which way and how far to move it to lower the loss
2. **Only the LoRA moves:** every LoRA weight changes at every step, each by an amount set by its gradient; the 27B's own weights never change
3. **The learning rate sets the step size:** it rises from near 0 over the first 10% of steps (398) to its peak, 2e-4, then falls along a cosine curve to 0 at the last step
4. **Repeat:** 3,984 steps of 4 conversations, once through the 15,933 examples (1 epoch)

**Like a student copying out worked solutions, with a teacher checking every line:** it picks up the habits the solutions show, here 年度 as April to March, and a failed query read, fixed and run again."""),
            callout("Training only rewards matching the reference text; it never runs the SQL. Whether the answers are right "
                    "on questions it hasn't seen is what the evaluations in Part 2 measure."),
            note("Learning rate: the run's per-step history (sft/loss/learning_rate) and its config (warmup_ratio 0.1, a "
                 "cosine schedule).")]),
        h2("How an answer is scored against the gold SQL"),
        p("Both queries run again on the read-only database, and their results are compared, never the SQL text. "
          "Each rule accepts more than the one before."),
        chart("fig_scoring_rules"),
        md("""- **Under every rule:** an answer without SQL, or whose SQL fails, is wrong; floats compare to 4 decimals, and 1 equals 1.0
- **Row order** counts only for ordered questions: the factory's top-k questions, and on Spider and BIRD a gold query with ORDER BY"""),
        note("Defined in src/ja_sql/sqlcheck.py. run_eval.py scores with scorers.execution_accuracy; the vote uses "
             "sqlcheck.results_agree."),
        h2("Cost analysis: all the money is analyst time", collapsed_blocks=[
            callout("Monthly saving = today − (escalated work + wrong answers + AI cost). Today: 1,000 × 30 min × "
                    "¥6,000/h = ¥3,000,000 a month."),
            chart("fig_cards")]),
        h2("Libraries behind this report"),
        md("""- **W&B:** wandb 0.31.3 (runs, Artifacts, Automations, the public API), weave 0.54.1 (traces, evaluations, scorers, the Monitor), wandb-workspaces 0.4.14 (this report and the saved views, in code)
- **Training:** openpipe-art 0.5.24 (the Serverless SFT job)
- **Model calls:** openai 2.54.0 (the OpenAI-compatible client for W&B Inference); httpx 0.29.0 (the MCP client and W&B GraphQL calls); Claude Code 2.1.346 (the CLI that runs Claude Haiku 5.5's samples, headless)
- **SQL:** sqlite3 from Python's standard library (the databases and every query); sqlglot 30.39.0 (parsing SQL to build the training mix)
- **Data:** datasets 5.2.0, huggingface-hub 2.6.0 and pyarrow 26.0.1 (Hugging Face downloads and the BIRD-SQL-Japanese dataset); gdown 6.5.2 (the Spider databases from Google Drive)
- **Translation bake-off:** unbabel-comet (COMET) and sacrebleu (chrF), in an environment of their own
- **Statistics:** the paired tests are this project's own code (src/ja_sql/stats.py, on Python's math module)
- **Tooling:** Python 3.12, uv 0.9.7 (environments), ruff (lint), python-dotenv 1.2.4 (settings from .env), GitHub Actions (the offline tests)"""),
        note("Every package with its exact version, dependencies included: requirements.lock in the repository."),
    ]
    return [b for b in out if b is not None]  # md() and note() give None for a block the report leaves out


def outline(blocks: list) -> list[str]:
    """The report as lines of text, one a block: its type and its text (links with their URLs; a panel grid, its panels'
    tables or titles), the blocks a collapsed heading holds indented under it. Two outlines differ when a block was
    edited, added, deleted, moved or collapsed: what stop_if_edited() compares."""
    def text(t) -> str:  # a string, or a list of strings, links and inline code
        if isinstance(t, (list, tuple)):
            return "".join(map(text, t))
        if hasattr(t, "url"):
            return f"[{text(t.text)}]({t.url})"
        return text(t.text) if hasattr(t, "text") else str(t)

    def panel(x) -> str:  # a custom chart's table, a table panel's table, a line plot's title
        query = getattr(x, "query", None)
        key = query.get("summaryTable", {}).get("tableKey") if isinstance(query, dict) else None
        return f"{type(x).__name__}({key or getattr(x, 'table_name', None) or getattr(x, 'title', None) or ''})"

    lines = []
    for b in blocks:
        lines.append(f"{type(b).__name__}: " + (", ".join(map(panel, b.panels)) if hasattr(b, "panels")
                                                 else text(getattr(b, "text", ""))))
        lines += ["    " + line for line in outline(getattr(b, "collapsed_blocks", None) or [])]
    return lines


def T(s):
    """s in the report's language: as written in English, through TR in Japanese."""
    return TR(s) if TR else s


def use_language(lang: str) -> None:
    """Build the English report (as written) or the Japanese one ("ja"): a report of its own, with its title and
    description from report_ja.json, its own snapshot, and every text and figure label through a report_i18n.Translator
    (the figures' through report_figures.LABELS), and its own layout (OMIT, COLLAPSE)."""
    global LANG, TR, TITLE, OLD_TITLES, DESCRIPTION, SNAPSHOT, OMIT, COLLAPSE
    LANG = lang
    if lang == "en":
        TR = F.LABELS = None
        OMIT = COLLAPSE = frozenset()
        TITLE, OLD_TITLES, DESCRIPTION, SNAPSHOT = ENGLISH
        return
    ja = I.load()
    TR, F.LABELS = I.Translator(ja["text"], ja["removed_numbers"]), I.Translator(ja["figures"])
    OMIT, COLLAPSE = frozenset(ja["omit"]), frozenset(ja["collapse"])
    TITLE, OLD_TITLES, DESCRIPTION = ja["title"], (), ja["description"]
    SNAPSHOT = ROOT / f"report_outline.{lang}.local.json"


def report_tables(signals: list[list]) -> dict:
    """The tables logged to the figures run as {table key: (columns, rows)} in the report's language: what the factory
    database holds, the signals on live traffic (signals_table()) and the scoring rules. The report shows none as a
    table panel: the first and the last are drawn as figures (table_figures()); the signals are logged only."""
    def rows(table):
        return [[T(x) for x in r] for r in table]
    return {FACTORY_TABLE: ([T(c) for c in FACTORY_COLUMNS], rows(FACTORY_ROWS)),
            SIGNALS_TABLE: ([T(c) for c in SIGNALS_COLUMNS], rows(signals)),
            SCORING_TABLE: ([T(c) for c in SCORING_COLUMNS], rows(SCORING_RULES))}


def table_figures() -> dict:
    """What the factory database holds and the scoring rules, each a table drawn as a figure
    (report_figures.fig_table()) from the same cells as report_tables(), in the report's language: logged to the
    figures run and drawn by the preset like every other figure. Keyed as TABLE_FIGURES."""
    def cells(table):
        return [[T(x) for x in r] for r in table]
    figs = {"fig_factory_data": F.fig_table([T(c) for c in FACTORY_COLUMNS], cells(FACTORY_ROWS), (120, 470, 290, 120),
                                            right=(3,)),
            "fig_scoring_rules": F.fig_table([T(c) for c in SCORING_COLUMNS], cells(SCORING_RULES), (210, 370, 420))}
    assert tuple(figs) == TABLE_FIGURES
    return figs


def look_up_all() -> bool:
    """Build everything the report shows, so the translators record every text it looks up: the blocks, and with
    results/, the figures and the tables. False without results/."""
    blocks("dry-run", "entity/preset")
    T(NO_EXAMPLE)  # shown only without the training data (CI): looked up here, so it's translated and checked too
    if not (RESULTS / f"{S31}_t0.jsonl").exists():
        return False
    F.draw_all(F.numbers())
    report_tables(signals_table())
    return True


def check_translation() -> None:
    """The Japanese report: build it (look_up_all()), then stop on any problem (report_i18n.problems()) in its texts,
    figure labels and table cells."""
    look_up_all()
    bad = ([] if TITLE else ["no title in report_ja.json"]) + I.problems(TR) + I.problems(F.LABELS)
    bad += I.extra_lines(F.LABELS)
    if bad:
        raise SystemExit(f"{len(bad)} translation problems (report_ja.json; --strings adds the missing keys):\n"
                         + "\n".join(bad[:80]))


def write_strings() -> None:
    """Write every English text the Japanese report shows into report_ja.json, in the order the report shows them, each
    with its translation if the file has one ("" if not); keys the report no longer uses are dropped. Needs results/
    and the training data's local copy (publishing downloads it): without them, their texts would count as unused."""
    if F.training_example() is None or not look_up_all():
        raise SystemExit("--strings needs results/ (make results) and the training data's copy (publish once)")
    ja = I.load()
    for part, tr in (("text", TR), ("figures", F.LABELS)):
        dropped = sorted(set(ja[part]) - set(tr.used))
        ja[part] = {k: ja[part].get(k, "") for k in tr.used}
        todo = sum(not v for v in ja[part].values())
        print(f"{part}: {len(ja[part])} keys, {todo} to translate, {len(dropped)} dropped (no longer in the report)")
    I.FILE.write_text(json.dumps(ja, ensure_ascii=False, indent=1) + "\n")
    print("wrote", I.FILE)


def published():
    """The project's report loaded as an editable report (the latest with this title or an earlier one), or None before
    the first publish."""
    import wandb
    import wandb_workspaces.reports.v2 as wr
    found = [r for r in wandb.Api(timeout=60).reports(f"{ENTITY}/{PROJECT}") if r.display_name in (TITLE, *OLD_TITLES)]
    return wr.Report.from_url(max(found, key=lambda r: r.updated_at).url) if found else None


def stop_if_edited(report, new_blocks: list) -> None:
    """Publishing replaces every block, and the report can also be edited in W&B's editor. So stop, printing the
    difference, when the live report matches neither what was last published from here (SNAPSHOT; with no snapshot,
    the new blocks) nor the new blocks: copy the edits into blocks() first, or publish over them with
    --overwrite-live-edits."""
    import difflib
    live, new = outline(report.blocks), outline(new_blocks)
    last = json.loads(SNAPSHOT.read_text()) if SNAPSHOT.exists() else new
    if live not in (last, new):
        diff = difflib.unified_diff(last, live, "last published" if SNAPSHOT.exists() else "these blocks",
                                    "live report", lineterm="", n=1)
        raise SystemExit("The live report changed since the last publish from here (or there's no record of one). "
                         "Copy the edits into blocks(), or publish over them with --overwrite-live-edits.\n"
                         + "\n".join(diff))


def save(report, new_blocks: list) -> str:
    """Update the project's report in place (report: published(); report.save() keeps its ID and URL), or create it
    (report None); then record the outline the server holds (SNAPSHOT), for the next publish to compare with."""
    import wandb_workspaces.reports.v2 as wr
    if report is None:
        report = wr.Report(project=PROJECT, entity=ENTITY, title=TITLE, description=DESCRIPTION, width=WIDTH,
                           blocks=new_blocks)
    else:
        report.title, report.description, report.width, report.blocks = TITLE, DESCRIPTION, WIDTH, new_blocks
    report.save()
    SNAPSHOT.write_text(json.dumps(outline(wr.Report.from_url(report.url).blocks), ensure_ascii=False, indent=0))
    return report.url


def main() -> None:
    """Check the numbers, then publish the report; with --dry-run, only build it. The module docstring lists the
    steps."""
    import report_figures as F
    # --help prints the module docstring with its line breaks
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="check the numbers and build the blocks; no W&B calls")
    ap.add_argument("--dump", type=Path, help="write every figure's shapes to this JSON file (for a local preview)")
    ap.add_argument("--figures-run", metavar="RUN_ID", help="update this report-figures run instead of starting one")
    ap.add_argument("--overwrite-live-edits", action="store_true",
                    help="publish even if the live report was edited in W&B since the last publish from here")
    ap.add_argument("--lang", choices=("en", "ja"), default="en",
                    help="ja: the Japanese report, a report of its own (translations: report_ja.json, report_i18n.py)")
    ap.add_argument("--strings", action="store_true",
                    help="with --lang ja: write every English text the report shows into report_ja.json, then stop")
    args = ap.parse_args()
    use_language(args.lang)
    if args.strings:
        if not TR:
            raise SystemExit("--strings is for --lang ja")
        write_strings()
        return
    have_results = (RESULTS / f"{S31}_t0.jsonl").exists()  # the fine-tuned 27B's first factory run stands for results/
    if have_results:
        check()
    elif not args.dry_run:  # never publish numbers that weren't checked
        raise SystemExit("no results/ to check the report's numbers against (make results)")
    else:
        print("check skipped: no results/ (make results)")
    if args.dry_run:
        # placeholder run and preset IDs: building the blocks calls no W&B API
        print(f"dry run: {len(blocks('dry-run', 'entity/preset'))} blocks built; nothing saved")
        if TR:  # the Japanese report: every text, figure label and table cell translated, and well
            check_translation()
            print("translations: ok")
        if args.dump and have_results:
            F.dump(F.draw_all(F.numbers()) | table_figures(), args.dump)
            print("wrote", args.dump)
        return
    require_entity()  # stops with a message when WANDB_ENTITY isn't set
    import wandb
    api = wandb.Api(timeout=120)
    # the training run's numbers, which check() and the figures read
    (RESULTS / "training_run.json").write_text(json.dumps(F.training_run(api, ENTITY, PROJECT), indent=1))
    data = ROOT / "artifacts" / f"{F.TRAINING_DATA}:v0"  # the training row the report shows comes from this copy
    if not (data / "sft_mix_v31.jsonl").exists():  # downloaded once, then reused
        api.artifact(f"{ENTITY}/{PROJECT}/{F.TRAINING_DATA}:v0", type="dataset").download(root=str(data))
    if F.training_example() is None:
        raise SystemExit(f"no training example in {data}")
    check()  # again, now with this training run's numbers
    # before anything is written to W&B: stop if the live report was edited since the last publish from here. The
    # outline leaves out the figures run and the preset, so placeholders do for them.
    report = published()
    if report is not None and not args.overwrite_live_edits:
        stop_if_edited(report, blocks("dry-run", "entity/preset"))
    figs = F.draw_all(F.numbers()) | table_figures()
    signals = signals_table()
    if TR:  # before anything is written to W&B
        check_translation()
    if args.dump:
        F.dump(figs, args.dump)
    preset = ensure_preset(api)
    print("preset:", preset)
    fig_run = log_figures(figs, signals, resume=args.figures_run)
    # every table the report shows must be on the server before the report points at it
    wait_for_tables(fig_run, sorted(figs) + list(report_tables(signals)))
    print("report:", save(report, blocks(fig_run, preset)))


if __name__ == "__main__":
    main()
