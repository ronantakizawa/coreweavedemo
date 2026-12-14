"""The W&B Report, the one the demo is presented from: the deck's story from the agenda to "Thank you!", in order,
then an appendix.

One section per slide, under the slide's title. Text is written out as short bullets. Every diagram and chart is
drawn by W&B itself: report_figures.py turns the logged results into shapes, this script logs them as tables to the
W&B run report-figures, and each panel draws one table with a custom-chart preset (a Vega-Lite spec). The training
section is the training run's own data: W&B draws its logged curves live from the run (CoreWeave Serverless SFT), three
rows of its training data, as the model saw them, are W&B tables logged to the same run as the figures (straight from
the dataset Artifact), as is the factory database's schema (read from data/factory.db), and the lineage links open
the live graph from the data to the run, the LoRA and its evaluations. The report shows one fine-tuned model and its
one training run.

The text's numbers are written in, so check() first recomputes them from the logged results (results/,
results/lenient/, results/training_run.json) and refuses to publish if any differ; the charts are computed from the
same results. Every evaluation the report shows ran on W&B Inference (scripts/pipeline_coreweave.sh), except the
closed-model comparison: Claude Haiku 5.5, each sample a headless Claude Code session (scripts/pipeline_claude_code.sh).

Publishing (main()), in order: check the numbers; fetch the training run's numbers into results/training_run.json;
download the training data Artifact for the three rows the report shows; check again, with the training run's numbers;
draw the figures; save the custom-chart preset (or reuse it); log the figures, the rows and the factory schema to the
report-figures run;
wait until the server's run summary has every table; save the report (wandb_workspaces.reports.v2). It needs
WANDB_ENTITY in .env. make report runs the dry run, and tests/test_report.py builds the blocks and runs check().

Usage:
  python scripts/build_deck_report.py --dry-run            # check the numbers, build the blocks; no W&B calls
  python scripts/build_deck_report.py --dry-run --dump F   # also write every figure's shapes to F for a preview
  python scripts/build_deck_report.py                      # fetch the training run, log the figures, publish
  python scripts/build_deck_report.py --figures-run ID     # the same, updating that figures run instead of a new one
Preview a dump: report_figures.py --render F --out DIR (needs vl-convert-python; see report_figures.preview).
Publishing updates the project's report in place (same report ID).
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

from _common import ENTITY, PROJECT, RESULTS, ROOT, read_jsonl, require_entity

sys.path.insert(0, str(ROOT / "src"))  # the project's package, ja_sql (check() imports it)
import report_figures as F  # noqa: E402 - the figures, and the names of the run and results the report shows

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
# English glosses of the training rows the report shows (report_figures.training_rows picks them): a newly picked row
# without a gloss stops the build
GLOSS = {"トランザクションのすべての日付と共有数を表示します。": "show the dates and share counts of all transactions",
         "「BOUND CHEAPER」というタイトルの映画の出演俳優IDをリストアップしてください。":
             "list the IDs of the actors in the film titled BOUND CHEAPER",
         "2025年度の日用品の返品数は合計でいくつ？":
             "how many household goods were returned in fiscal 2025, April 2025 to March 2026?"}
ROW_TABLE = "training_row_{}"  # summary key of each training row's table in the figures run, by source
# The factory database the test asks about, as a table in the figures run: one line per database table. The
# English names are written in: a table missing from SCHEMA_GLOSS stops the build.
SCHEMA_TABLE, SCHEMA_COLUMNS = "factory_schema", ["Table", "Rows", "Columns", "Holds"]
SCHEMA_GLOSS = {"工場": "plants", "製品": "products", "生産実績": "production", "設備": "equipment",
                "停止記録": "downtime"}
# The closed-model comparison as a table in the figures run: Claude Haiku 5.5 and the two open configurations it is
# compared with, one line each (closed_table())
CLOSED_TABLE = "open_vs_closed"
CLOSED_COLUMNS = ["Configuration", "Served by", "Factory accuracy, exact columns", "Factory accuracy, answer contained",
                  "Safe automation, exact columns", "Safe automation, answer contained",
                  "Unseen databases, answer contained: manufacturing · Spider dev · BIRD dev",
                  "AI cost per 1,000 factory questions", "Median time a factory question"]
# How an answer's SQL is matched with the gold SQL (src/ja_sql/sqlcheck.py), as a table in the figures run: one line
# per rule, each accepting more than the one before. check() tests each claim on small results.
SCORING_TABLE, SCORING_COLUMNS = "scoring_rules", ["Rule", "Accepts", "Used for"]
SCORING_RULES = [
    ["same_result", "same rows, same columns, same column order", "the building block of same_result_lenient"],
    ["same_result_lenient",
     "also columns in another order (up to 4 columns), and a names-only answer to a top-k question",
     'the score run_eval.py records on every test set ("strict" and "exact columns" in this report), and the vote: '
     "whether two samples agree (row order ignored)"],
    ["result_contains",
     "also extra columns, as long as some of the answer's columns reproduce the gold result exactly",
     'rescore_lenient.py\'s "answer contained" score ("lenient" in this report): Spider dev, BIRD dev with its '
     "flagged questions, manufacturing, and the factory test in the open-vs-closed comparison; rescore_stated.py: "
     "the SQL Haiku's answers state"],
]
# Comparing two evaluations on Weave's comparison page, as a table in the figures run: two different tests side by
# side, against the same test (compare_table())
COMPARE_TABLE, COMPARE_COLUMNS = "compare_tests", ["Compared", "Two different tests", "The same test"]
# The evaluations fig_compare shows, as Weave's comparison page links them: gpt-oss-120b (the baseline) and the
# fine-tuned 27B, glossary on, run 1 (rescore_grounded.py prints the same IDs)
COMPARE_EVALS = {"factory": ("01a2664d-c198-74fb-803e-e0baec30fd23", "01a265be-5865-7c21-8a69-acc66fa1fcf7"),
                 "spider": ("01a26664-7b22-7ee3-8db6-667714799abd", "01a265f8-ebd4-717a-8edc-c53bd7b9113b")}
# The signals on live traffic (setup_monitors.py) as a table in the figures run: each signal, and the two measures that
# need no judge, with how it's scored, when someone looks and why, and what the traffic of Dec 14 showed
# (signals_table(), from results/signals_check.json, which signals_check.py writes)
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
CLAUDE = F.CLAUDE_RUNS  # Claude Haiku 5.5, run by Claude Code with the same prompt, tools and harness
# the configurations of the closed-model comparison: (name, results prefix, where the model runs)
CLOSED_CONFIGS = (("Claude Haiku 5.5 + glossary", CLAUDE, "Claude Code (Anthropic)"),
                  ("gpt-oss-120b + glossary", BIG, "W&B Inference"),
                  ("fine-tuned 27B + glossary", S31, "W&B Inference"))
# Lenient accuracy on the databases never seen in training (base 27B, fine-tuned 27B, gpt-oss), and the share right
# when the 3 samples agree there (fine-tuned 27B, gpt-oss): the numbers the text states
UNSEEN = {"manufacturing_ja": [41.1, 53.8, 50.7], "spider_dev_ja": [56.9, 76.0, 69.2], "bird_dev_ja": [46.2, 53.2, 51.6]}
UNSEEN_AGREED = [79.7, 77.7]
# the open configurations' unseen accuracy as the open-vs-closed section states it: gpt-oss, then the fine-tuned 27B
UNSEEN_OPEN = [50.7, 69.2, 51.6, 53.8, 76.0, 53.2]
# Panel height for a figure: report panel grids use 32 px rows with 16 px gaps; a figure is drawn to fill an assumed
# ~1,000 px wide panel, plus ~44 px for the panel's title bar.
# ROW_PX is one grid row and its gap (32 + 16); chart() in blocks() turns a figure's size into rows.
PANEL_PX, CHROME_PX, ROW_PX = 1000, 44, 48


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
    # every evaluation on W&B Inference (the open models; the Claude comparison is counted on its own): questions
    # answered (3 samples each) and their cost
    files = ([f"{m}_t{t}" for m in (S31, BIG, BASE) for t in range(3)] + [f"{F.BIG0_RUNS}_t0", f"{F.THINK_RUNS}_t0"]
             + [f"{S31}-factory_probe_t{t}" for t in range(3)]
             + [f"{m}-{s}_t0" for m in (S31, BIG, BASE) for s in (*UNSEEN, "bird_dev_ja_flagged")])
    evals = [r for f in files for r in rows(f)]
    checks.append(("the evaluations on W&B Inference: questions answered, $ at list prices", [10560, 87.54],
                   [len(evals), sum(r["cost_usd"] for r in evals)], 0.005))
    # the case for the fine-tuned 27B (its own section): exact-format accuracy on two more databases, speed, tokens,
    # gpt-oss's empty replies, and the price per question on W&B Inference's list and on OpenRouter's
    from ja_sql.models import load_prices, price_for
    listed = load_prices()
    wb = {m: price_for(i, listed) for m, i in ((S31, "Qwen/Qwen3.8-27B"), (BIG, "openai/gpt-oss-120b"))}
    other = json.loads((ROOT / "prices_openrouter.json").read_text())
    orp = {S31: other["Qwen/Qwen3.8-27B"], BIG: other["openai/gpt-oss-120b"]}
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
                [wb[S31][i] / wb[BIG][i] for i in (0, 1)], 0.5),
               ("case: $ a question at OpenRouter's list prices: fine-tuned 27B, gpt-oss", [0.0017, 0.0022],
                [(tok[m][0] * orp[m][0] + tok[m][1] * orp[m][1]) / 1e6 for m in (S31, BIG)], 0.00005)]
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
    # Open vs closed (its own section): Claude Haiku 5.5 next to the two open configurations on the factory test, 3
    # runs each, as the section's table shows them (closed_comparison()); the paired tests under the answer-contained
    # rule, runs pooled; and the SQL Haiku's answers state against the SQL the harness scored (rescore_stated.py)
    closed = closed_comparison()
    hk, oss, ft = (closed[name] for name, _, _ in CLOSED_CONFIGS)

    def pooled(a_name: str, b_name: str) -> dict:  # McNemar, answer contained: the 3 runs paired by run and question
        x, y = [], []
        for t in range(3):
            ra = {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{a_name}_t{t}.jsonl")}
            rb = {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{b_name}_t{t}.jsonl")}
            x += [ra[i] for i in sorted(ra)]
            y += [rb[i] for i in sorted(ra)]
        return mcnemar_exact(x, y)

    stated = [r for t in range(3) for r in read_jsonl(RESULTS / "stated" / f"{CLAUDE}_t{t}.jsonl")]  # 351 × 3 samples

    def unseen_pair(m: str, s: str) -> dict:  # McNemar on one unseen database (answer contained): m is A, Haiku B
        o = {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{m}-{s}_t0.jsonl")}
        h = {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{CLAUDE}-{s}_t0.jsonl")}
        return mcnemar_exact([o[i] for i in sorted(o)], [h[i] for i in sorted(o)])

    # every question Haiku answered: the factory runs and the unseen databases, the flagged BIRD questions included
    haiku_all = ([r for t in range(3) for r in rows(f"{CLAUDE}_t{t}")]
                 + [r for s in (*UNSEEN, "bird_dev_ja_flagged") for r in rows(f"{CLAUDE}-{s}_t0")])
    checks += [("closed, Haiku: accuracy exact, contained; safe automation exact, contained", [2.8, 80.1, 0.0, 24.5],
                [hk[k] for k in ("acc_exact", "acc_contained", "safe_exact", "safe_contained")], pct),
               ("closed, contained: accuracy gpt-oss, fine-tuned 27B; safe automation gpt-oss, fine-tuned 27B",
                [98.6, 97.7, 98.6, 88.0], [oss["acc_contained"], ft["acc_contained"], oss["safe_contained"],
                                           ft["safe_contained"]], pct),
               ("closed, paired p (contained), Haiku vs gpt-oss and vs the fine-tuned 27B: below 0.0001", [0, 0],
                [pooled(BIG, CLAUDE)["p_value"], pooled(S31, CLAUDE)["p_value"]], 0.0001),
               # "only answers all 3 samples agree on": the threshold the 1% limit picks in each run is 1.0
               ("closed, Haiku (contained): the confidence threshold of each run", [1.0, 1.0, 1.0],
                [summarize(read_jsonl(RESULTS / "lenient" / f"{CLAUDE}_t{t}.jsonl"), a,
                           guard="mismatch")["chosen"]["threshold"] for t in range(3)], 0),
               ("closed, Haiku samples, %: right then a check scored; stated SQL right; scored SQL right",
                [18.2, 95.1, 77.1], [100 * sum(r[k] for r in stated) / len(stated)
                                     for k in ("earlier_ok", "stated_ok", "scored_ok")], pct),
               ("closed, Haiku: $ a question", [0.0041], [hk["usd"]], 0.00005),
               # "5×" and "half": whole multiples, and a half to the nearest tenth
               ("closed, Haiku's cost: multiple of gpt-oss", [5], [hk["usd"] / oss["usd"]], 0.5),
               ("closed, Haiku's cost: share of the fine-tuned 27B", [0.5], [hk["usd"] / ft["usd"]], 0.05),
               ("closed, median seconds a question: Haiku, gpt-oss, fine-tuned 27B", [8.5, 7.9, 4.1],
                [hk["median_s"], oss["median_s"], ft["median_s"]], 0.05),
               ("closed, unseen (contained): Haiku on manufacturing, Spider dev, BIRD dev", [39.6, 49.3, 41.1],
                hk["unseen"], pct),
               ("closed, unseen: gpt-oss, then the fine-tuned 27B, as the table shows them", UNSEEN_OPEN,
                oss["unseen"] + ft["unseen"], pct),
               # paired p on each unseen database, Haiku against gpt-oss and the fine-tuned 27B, then the untrained
               # 27B on Spider dev and BIRD dev: all below 0.0001
               ("closed, unseen paired p below 0.0001: vs gpt-oss, vs the fine-tuned 27B, vs the untrained 27B",
                [0] * 8, [unseen_pair(m, s)["p_value"] for m in (BIG, S31) for s in UNSEEN]
                + [unseen_pair(BASE, s)["p_value"] for s in ("spider_dev_ja", "bird_dev_ja")], 0.0001),
               ("closed, unseen: the untrained 27B ahead of Haiku on Spider dev and BIRD dev", [1, 1],
                [unseen_pair(BASE, s)["only_a"] > unseen_pair(BASE, s)["only_b"] for s in ("spider_dev_ja", "bird_dev_ja")],
                0),
               ("closed, Haiku's evaluations: questions answered, $ at list prices", [3415, 18.81],
                [len(haiku_all), sum(r["cost_usd"] for r in haiku_all)], 0.005)]
    # Part 2, comparing evaluations in Weave: the table (compare_table()) and fig_compare's measures, run 1 of each on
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
    checks += [("compare table, accuracy: gpt-oss without the glossary (factory), the fine-tuned 27B on BIRD dev's "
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


def log_figures(figs: dict, rows: list[dict], schema: list[list], closed: list[list], compare: list[list],
                signals: list[list], resume: str | None = None) -> str:
    """Log each figure as a table in the run's summary, where the report's charts read it (summaryTable): logging
    a table to the history doesn't put it in the summary. The training rows (one turn a line), the factory schema
    (factory_schema(), one database table a line), the closed-model comparison (closed_table(), one configuration
    a line), the two ways to compare evaluations (compare_table(), one side a line), the signals on live traffic
    (signals_table(), one signal a line) and the scoring rules (SCORING_RULES, one rule a line) go in as tables of
    their own, which the report shows as W&B table panels. With resume, update that run instead of starting one."""
    import wandb
    from report_figures import COLUMNS, ROW_COLUMNS
    # A new run, or with resume that run again (resume="must": fail rather than start a new run if the ID doesn't
    # exist). entity None: the account's default entity. The config records the figures, the script that drew them
    # and the preset that draws them in the report.
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="report-figures", name="report-figures",
                     id=resume, resume="must" if resume else None,
                     config={"figures": sorted(figs), "drawn_by": "scripts/report_figures.py", "preset": preset_name()})
    # each figure's shapes under its key (the panel's tableKey), then each training row's turns under ROW_TABLE
    run.summary.update({k: wandb.Table(columns=COLUMNS, data=f.table()) for k, f in figs.items()})
    run.summary.update({ROW_TABLE.format(r["source"]): wandb.Table(columns=ROW_COLUMNS, data=r["turns"]) for r in rows})
    run.summary[SCHEMA_TABLE] = wandb.Table(columns=SCHEMA_COLUMNS, data=schema)
    run.summary[CLOSED_TABLE] = wandb.Table(columns=CLOSED_COLUMNS, data=closed)
    run.summary[COMPARE_TABLE] = wandb.Table(columns=COMPARE_COLUMNS, data=compare)
    run.summary[SIGNALS_TABLE] = wandb.Table(columns=SIGNALS_COLUMNS, data=signals)
    run.summary[SCORING_TABLE] = wandb.Table(columns=SCORING_COLUMNS, data=SCORING_RULES)
    run.finish()  # uploads everything; the server's copy of the summary catches up later (wait_for_tables())
    return run.id


def closed_comparison() -> dict:
    """Claude Haiku 5.5 next to the two open configurations on the factory test, 3 runs each: per configuration, the
    mean over its runs of accuracy and safe automation under both rules (exact columns: run_eval.py's score; answer
    contained: rescore_lenient.py's), the AI cost per question at list prices and the median seconds a question
    (3 samples in parallel); and its accuracy on the 3 unseen databases (one run each, answer contained).
    closed_table() and check() both read it."""
    from ja_sql.business import load_assumptions, summarize
    a = load_assumptions(ROOT / "business_assumptions.json")  # the 1% wrong-answer limit
    out = {}
    for name, k, _ in CLOSED_CONFIGS:
        runs = {"exact": [read_jsonl(RESULTS / f"{k}_t{t}.jsonl") for t in range(3)],
                "contained": [read_jsonl(RESULTS / "lenient" / f"{k}_t{t}.jsonl") for t in range(3)]}
        m = {}
        for rule, rs in runs.items():
            m[f"acc_{rule}"] = statistics.mean(100 * sum(r["correct"] for r in recs) / len(recs) for recs in rs)
            m[f"safe_{rule}"] = statistics.mean(100 * summarize(recs, a, guard="mismatch")["chosen"]["automation_rate"]
                                                for recs in rs)
        recs = [r for rs in runs["exact"] for r in rs]
        m["usd"] = statistics.mean(r["cost_usd"] for r in recs)
        m["median_s"] = statistics.median(r["latency_s"] for r in recs)
        m["unseen"] = [100 * statistics.mean(r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{k}-{s}_t0.jsonl"))
                       for s in UNSEEN]  # manufacturing, Spider dev, BIRD dev
        out[name] = m
    return out


def closed_table() -> list[list]:
    """The closed-model comparison as table lines (closed_comparison()), formatted as the report shows them."""
    c = closed_comparison()
    return [[name, where, *(f"{c[name][k]:.1f}%" for k in ("acc_exact", "acc_contained", "safe_exact", "safe_contained")),
             " · ".join(f"{x:.1f}%" for x in c[name]["unseen"]), f"${1000 * c[name]['usd']:.2f}",
             f"{c[name]['median_s']:.1f} s"] for name, _, where in CLOSED_CONFIGS]


def compare_table() -> list[list]:
    """What each side of a Weave comparison was, and its accuracy, as table lines: two different tests (gpt-oss-120b
    without the glossary on the factory test, the fine-tuned 27B on BIRD dev's 43 flagged questions) against the same
    test (both on the factory test with the glossary). Run 1 of each."""
    def acc(name: str) -> float:
        return 100 * statistics.mean(r["correct"] for r in read_jsonl(RESULTS / f"{name}_t0.jsonl"))
    mixed, same = (acc(F.BIG0_RUNS), acc(f"{S31}-bird_dev_ja_flagged")), (acc(BIG), acc(S31))
    return [["gpt-oss-120b", "factory test, glossary off", "factory test, glossary on"],
            ["fine-tuned 27B", "BIRD dev's 43 flagged questions, glossary on", "factory test, glossary on"],
            ["Accuracy: gpt-oss-120b vs fine-tuned 27B", *(f"{a:.1f}% vs {b:.1f}%" for a, b in (mixed, same))]]


def compare_page(evals: tuple[str, str]) -> str:
    """Weave's comparison page of two evaluation calls (the first is the baseline), on its summary tab."""
    return (f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/weave/compare-evaluations"
            f"?evaluationCallIds=%5B%22{evals[0]}%22%2C%22{evals[1]}%22%5D&tab=summary")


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


def factory_schema() -> list[list]:
    """The factory database the test asks about (data/factory.db, from make data), one line per table: its name, row
    count, columns and what it holds, all read from the database itself."""
    import sqlite3
    db = sqlite3.connect(f"file:{ROOT / 'data' / 'factory.db'}?mode=ro", uri=True)  # read-only; a missing file fails
    one = lambda sql: db.execute(sql).fetchall()  # noqa: E731
    plants = [n for (n,) in one('SELECT "工場名" FROM "工場" ORDER BY "工場ID"')]
    kinds = one('SELECT "製品区分", COUNT(*) FROM "製品" GROUP BY 1 ORDER BY MIN("製品ID")')
    first, last = one('SELECT MIN("生産日"), MAX("生産日") FROM "生産実績"')[0]
    fy = lambda d: int(d[:4]) - (int(d[5:7]) < 4)  # noqa: E731  (年度: a fiscal year starts in April)
    per_plant = {n for (n,) in one('SELECT COUNT(*) FROM "設備" GROUP BY "工場ID"')}
    machines = [n for (n,) in one('SELECT "設備名" FROM "設備" GROUP BY 1 ORDER BY MIN("設備ID")')]
    stop_first, stop_last = one('SELECT MIN("停止日"), MAX("停止日") FROM "停止記録"')[0]
    causes = [c for (c,) in one('SELECT "原因" FROM "停止記録" GROUP BY 1 ORDER BY COUNT(*) DESC')]
    holds = {
        "工場": ", ".join(plants) + ", with their prefectures",
        "製品": f"{sum(n for _, n in kinds)} products in {len(kinds)} categories (製品区分): "
               + ", ".join(f"{k} {n}" for k, n in kinds),
        "生産実績": f"daily output (生産数) and defects (不良数) per plant and product, {first} to {last} "
                 f"(fiscal {fy(first)} to {fy(last)})",
        "設備": f"{'-'.join(map(str, sorted(per_plant)))} machines per plant: " + ", ".join(machines),
        "停止記録": f"machine stops: date, minutes (停止分) and cause, {stop_first} to {stop_last}; causes: "
                 + ", ".join(causes),
    }
    out = []
    for (t,) in one("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid"):  # in creation order
        columns = ", ".join(r[1] for r in db.execute(f'PRAGMA table_info("{t}")'))
        out.append([f"{t} ({SCHEMA_GLOSS[t]})", one(f'SELECT COUNT(*) FROM "{t}"')[0][0], columns, holds[t]])
    return out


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
    E, P = ENTITY, PROJECT
    h1, h2, p, callout = wr.H1, wr.H2, wr.P, wr.CalloutBlock  # the block types, by short names

    def md(text: str):  # escape $ and ~ so they print as written (no inline math, no strikethrough)
        return wr.MarkdownBlock(text.replace("$", "\\$").replace("~", "\\~"))

    def note(text: str):  # the slide's footnote
        return md(f"*{text}*")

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
        is a system metric keyed by the training worker's name, so it is matched by a pattern."""
        # exponential smoothing (factor 0.8) for the noisy per-step curves; the raw values stay visible, faint
        smooth = {"smoothing_factor": 0.8, "smoothing_type": "exponential", "smoothing_show_original": True}
        # (title, metric, smoothing); the learning rate and peak memory need none
        plots = [("Training loss", "sft/loss/train", smooth), ("Learning rate", "sft/loss/learning_rate", {}),
                 ("Gradient norm", "sft/loss/grad_norm", smooth),
                 ("Tokens per second", "sft/throughput/train_logical_tok_per_s", smooth),
                 ("Peak GPU memory (bytes)", "sft/pipeline/peak_memory_bytes", {})]
        # by training step, in a 3 × 2 grid: each panel 8 of the grid's 24 columns wide and 6 rows tall
        panels = [wr.LinePlot(title=t, x="sft/gradient_step", y=[k], **kw,
                              layout=wr.Layout(x=8 * (i % 3), y=6 * (i // 3), w=8, h=6))
                  for i, (t, k, kw) in enumerate(plots)]
        # The sixth slot: GPU utilization by wall-clock time (system metrics are sampled over time, not per step). The
        # trailing / keeps only series keyed by a worker (system.gpu.0.gpu/l:<worker>): unkeyed ones come from the Mac
        # that submitted the job (setup_workspaces.worker_gpu).
        panels.append(wr.LinePlot(title="GPU utilization (%)", x="WallTime", metric_regex=r"^system[./]gpu\.0\.gpu/",
                                  layout=wr.Layout(x=16, y=6, w=8, h=6)))
        # a run set of the training run alone (its run ID is its name)
        return wr.PanelGrid(runsets=[wr.Runset(E, P, "Training run", filters=f"ID == '{F.TRAINING_RUN}'")],
                            panels=panels, hide_run_sets=True)

    def row_table(key: str, lines: int):
        """A table of the figures run (a training row, one turn a line; or the factory schema, one database table a
        line) as a W&B table panel, tall enough for its lines."""
        # about 34 px a line plus 120 px for the panel's header, in grid rows: at least 8, at most 14 (one screen)
        h = min(14, max(8, math.ceil((34 * lines + 120) / ROW_PX)))
        # WeavePanelSummaryTable shows a table from the run's summary ("Weave" names W&B's panel system here, not the
        # Weave tracing toolkit)
        return wr.PanelGrid(runsets=[wr.Runset(E, P, "Report figures", query="",
                                               filters=f"Metric('ID') == '{fig_run}'")],
                            panels=[wr.WeavePanelSummaryTable(table_name=key, layout=wr.Layout(x=0, y=0, w=24, h=h))],
                            hide_run_sets=True)

    def training_row_tables() -> list:
        """Three rows of the training data as the model saw them, straight from the dataset Artifact, each a W&B table
        of its turns: the tool definitions, the system prompt, the question, every tool call and result, the answer."""
        rows = F.training_rows()  # empty until the dataset Artifact is downloaded (main() does it when publishing)
        if not rows:
            return [md("*Three rows of the training data appear here when the dataset Artifact is downloaded "
                       "(publishing does).*")]
        source = {"spider": "Spider (MultiSpider's Japanese)", "bird": "BIRD (our Japanese)",
                  "calendar": "Fiscal-calendar example"}
        out = [md(f"**Three rows of sft-mix-v3.1, as the model saw them** ([all 15,933 rows]({DATA_FILES})): every "
                  "turn in order, from the tool definitions and the system prompt to the answer.")]
        for r in rows:
            # a caption (the database, the question and its English gloss: a row missing from GLOSS stops the build
            # with a KeyError), then the row's table
            out += [md(f"**{source[r['source']]}**, database `{r['db']}`: 「{r['question']}」 ({GLOSS[r['question']]})"),
                    row_table(ROW_TABLE.format(r["source"]), len(r["turns"]))]
        return out

    # The sections in the deck's order: "# N" is the slide's number in the deck, and part() opens each part. A section
    # is an H2 (the slide's title), then its text, figure panels (chart()), callouts and a footnote (note()).
    return [
        # 2
        h2("Agenda"),
        md("""1. **Project overview:** the business problem and why this project
2. **Part 1: The agent and the fine-tuned model:** the training architecture, the harness (the glossary, the 3-sample vote, the 年度 guardrail), tracing in Weave, the training run on CoreWeave Serverless SFT
3. **Part 2: Evaluations and results:** the factory database behind the test, the fine-tuned 27B vs gpt-oss-120b, unseen databases, comparing evaluations in Weave, what the harness adds, signals on live traffic, and a closed model (Claude Haiku 5.5) on the same harness
4. **Part 3: Business and cost:** the AI cost per question at W&B Inference prices, why choose the fine-tuned 27B, where the money is
5. **Part 4: Benefits of CoreWeave Forge:** the CoreWeave tools used and where, what keeps a customer on CoreWeave, and what Forge took off my hands
6. **Design decisions:** the bets this project made and what each bought, how the training data was built, which evaluation results decide, and the practices that kept the numbers honest
7. **Final remarks:** next steps
8. **Appendix:** the agent's three tools, where the training and test data come from, how an answer is scored, and the libraries behind this report"""),

        # Project overview: the project and its results on one slide (3), why it matters (4), the four parts (6)
        *part("Project overview"),
        # 3
        h2("A Japanese analytics assistant, built with W&B"),
        md("""- **Build:** a tool-calling agent that answers Japanese questions by running SQL on SQLite; a synthetic factory database (evaluation only) and a logistics database (training only)
- **Evaluate:** Weave evaluations of 117 held-out questions, 3 runs each, scored by executing the SQL, the open models served by W&B Inference; measured as safe automation and monthly saving. A closed model, Claude Haiku 5.5, ran the same test through the same harness for comparison
- **Guard:** escalate (hand the question to an analyst instead of answering) when the 3 samples disagree, or when they agree on the wrong 年度 period (the 年度 guardrail)
- **Train:** a LoRA on Qwen3.8-27B with CoreWeave Serverless SFT, nothing to provision; the run's loss, throughput and GPU metrics in W&B Models, the data and the LoRA as Artifacts
- **Result:** the fine-tuned 27B (a quarter of the size) ties gpt-oss-120b on the factory questions (97.7% vs 98.6%, p = 0.58); fine-tuning takes the same 27B from 86.0% and no safe automation to 88.0% answered automatically and correctly. gpt-oss-120b still automates more (98.6%), at 1/10 of the cost per question
- **Harness:** the glossary, a 3-sample vote and the 年度 guardrail take gpt-oss-120b from 0.0% to 98.6% answered automatically and correctly, with 1 wrong answer in 351 (0.3%)
- **Real data:** on databases never seen in training, the fine-tuned 27B is ahead of gpt-oss-120b on Spider dev (76.0% vs 69.2%) and level on BIRD dev (53.2% vs 51.6%) and manufacturing (53.8% vs 50.7%)"""),
        # 4
        h2("Why this project: trust, time and cost"),
        md("""- **Today:** plant managers ask analysts and wait days: 1,000 questions × 30 min × ¥6,000/h = ¥3,000,000 a month
- **Risk:** a wrong number in a management report: assumed ¥50,000 each; at most 1% of questions
- **Why generic models fail:** Japanese business questions use their own calendar. 年度 (nendo) is the fiscal year, April to March, so 「2025年度」 means April 2025 to March 2026, not calendar 2025; add its halves (上期/下期), its quarters (四半期), era years (令和) and Japanese table names
- **Execution gives the answer key:** text-to-SQL can be scored exactly by running the query, so the evaluation is trustworthy
- **Same question, misread period, wrong number:** 「2025年度上期」 read right (April to September) gives **842** defects; read as January to June, 907. The gap is 65 (8%), and both queries run without error and look plausible."""),
        callout("Off the shelf, gpt-oss-120b gets 57% of 年度 and 75% of 四半期 questions right."),
        # 6
        h2("The four parts"),
        md("""1. **Part 1:** The agent and the fine-tuned model
2. **Part 2:** Evaluations and results
3. **Part 3:** Business and cost
4. **Part 4:** Benefits of CoreWeave Forge"""),

        # 7
        # Part 1: the training architecture (9), the harness (the glossary, the 3-sample vote (10), the 年度 guardrail
        # (11)), tracing in Weave, the training data as the model saw it (12), how it was built (14), the training run in
        # W&B (15)
        *part("Part 1: The agent and the fine-tuned model", "Weave traces the agent; W&B Models tracks the fine-tune"),
        # 9
        h2("Training architecture: a LoRA fine-tune on CoreWeave Serverless SFT"),
        chart("fig_training"),
        note("scripts/train_sft_serverless.py (ART 0.5.24, ServerlessBackend), scripts/run_eval.py and "
             "scripts/pipeline_coreweave.sh (the evaluations, on W&B Inference). The LoRA's settings are in its "
             "Artifact (adapter_config.json)."),
        # added: the glossary
        h2("The glossary: what 年度 means, in six lines"),
        p("The harness is everything around the model that isn't the model: the system prompt with this glossary, the "
          "read-only SQL tools, the 3-sample vote and the 年度 guardrail. The glossary is its simplest part: six lines "
          "of business-calendar rules added to the system prompt of every request, and of every training example, so "
          "the fine-tuned model learned with it."),
        md("""- **年度 (nendo), the fiscal year:** 「YYYY年度」 runs from April 1 of YYYY to March 31 of the next year. Japanese companies and the government plan and report by 年度, so 「2025年度」 is April 2025 to March 2026, not calendar 2025
- **上期 / 下期 (kamiki / shimoki), the fiscal halves:** 上期 is April to September, 下期 October to March
- **四半期 (shihanki), quarters of the fiscal year:** 第1四半期 (Q1) is April to June, Q2 July to September, Q3 October to December, Q4 January to March of the next year
- **令和 (Reiwa), the imperial era:** 令和N年 is the year 2018 + N, so 令和7年 is 2025
- **年 alone, the calendar year:** 「2025年」 without 度 is January to December
- **Rates:** answered as a decimal (0.0312), not a percentage"""),
        callout("Why it matters: off the shelf, gpt-oss-120b reads 「2024年度」 as the calendar year and gets 57% of 年度 "
                "questions right; with these six lines, 100%, and 82.1% → 99.1% overall (Part 2: the biggest lever). "
                "What the glossary can't guarantee, the guardrail checks (two sections on)."),
        note("In the prompt the six rules are written in Japanese (src/ja_sql/agent.py, GLOSSARY). Accuracy: the factory "
             "test, gpt-oss-120b's first run without and with the glossary."),
        # 10
        h2("Confidence = agreement of 3 samples"),
        p("Each question is answered 3 times, independently (temperature 0.7). The answer goes out when the samples "
          "agree: all 3 return the same rows, or 2 of 3 where that still keeps wrong answers under 1% (the threshold, "
          "below); otherwise the question is escalated to an analyst."),
        chart("fig_agreement"),
        md("""**Why agreement:** the model can't say when it's wrong, so answering or escalating needs a signal measured on every answer:

- **It separates right from wrong:** on the factory test (3 runs), the fine-tuned 27B's answers were wrong 0.3% of the time when all 3 samples agreed and 12.1% when they split; gpt-oss-120b's, 0% and 8.3%
- **It works for any model:** it compares the rows the queries return, not the SQL text or the model's internals, so two different queries that return the same rows agree
- **It's cheap:** the 3 samples run in parallel; with gpt-oss-120b a question costs $0.00082, all 3 samples included
- **Its blind spot:** all 3 samples can agree on the same mistake (a misread 年度, or the wrong column), hence the guardrail (next section). On databases never seen in training, agreed answers are right only 79.7% of the time for the fine-tuned 27B (gpt-oss-120b: 77.7%), so a new database starts with an analyst checking the answers

**Escalate = hand to an analyst:** the assistant doesn't answer. It replies 「担当者に確認します」 ("I'll check with the person in charge") with the reason (the samples disagree, or the period check failed), and the question goes to an analyst, who answers it the way it's done today: about 30 minutes, ¥3,000 of their time.

**The threshold:** the most automation with wrong answers at most 1%. Every measure is a share of all questions:

- **Safe automation:** answered automatically and correct
- **Wrong-answer rate:** answered automatically but wrong
- **Escalation rate:** handed to an analyst
- **Cost per question:** the AI cost of the 3 samples
- **Monthly saving:** today − (escalated + wrong + AI)

**How it's measured:** 117 factory questions in 7 categories, 3 runs per configuration, 5 scorers (execution accuracy, grounded numbers, efficiency, guardrail, LLM judge), the open models served by W&B Inference (the closed model at the end of this part runs through Claude Code). Same questions, tools, step limit, concurrency and scorer for every model; API errors counted separately; differences checked with McNemar's test. When gpt-oss-120b replies with neither text nor a tool call, which happens on W&B Inference, the harness asks again (up to twice)."""),
        # 11
        h2("年度 guardrail: agreeing on the wrong period escalates"),
        p("The failure confidence can't stop: when all 3 samples read 「2025年度」 (fiscal 2025: April 2025 to March "
          "2026) as January to December, they agree on the same wrong range. The guardrail compares the SQL's dates "
          "with the period the question names, and escalates when they don't match."),
        chart("fig_guardrail"),
        md("""- **Three verdicts:** *ok* (the dates match: no change), *mismatch* (clearly different: escalate), *unverifiable* (no readable dates: counted)
- **A Weave guardrail:** the draft runs as an op and call.apply_scorer scores it, so the verdict is on every trace; it's a rule, so it costs nothing per call
- **Checked on the gold SQL:** 0 false alarms on all 390 gold queries; calendar misreads, strftime('%Y') and wrong quarters all come out as mismatches"""),
        # added: tracing in Weave, one question end to end (every number checked in check())
        h2("Tracing in Weave: one question, end to end"),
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
             "match the trace's calls."),
        # 12
        # links to the live lineage graphs, then the three training rows as W&B tables (training_row_tables())
        h2("What the training run records"),
        p(["Live in W&B: ", wr.Link("the LoRA's lineage", LORA_LINEAGE), " opens W&B's lineage graph end to end: the "
           "training data, the Serverless SFT run that used it, the LoRA it produced and the evaluation runs that "
           "loaded it. ", wr.Link("The training data's lineage", LINEAGE), " shows the datasets it was built from. "
           "Click a node to open that artifact or run."]),
        *training_row_tables(),
        note("Rows from the Artifact sft-mix-v3.1 (report_figures.training_rows: the first Spider and BIRD rows, and the "
             "first 年度 calendar row, whose final query has at most 150 characters), every turn in full; a tool call "
             "is written as name(arguments). English glosses are ours. Row count from results/mix_v3_stats.json and "
             "data/sft_measure_v31.jsonl."),
        # 14
        h2("How the training data was built"),
        md("""1. **Sources:** Spider in MultiSpider's human Japanese; BIRD in English; our fiscal-calendar examples
2. **Translate BIRD:** a bake-off on Spider dev against human Japanese; value preservation decides (below)
3. **Add targeted examples:** 42 logistics questions where the measure named (不良数 defects, not 停止分 downtime) decides the table, every phrasing for every measure, each × 5
4. **Build the training data:** 15,933 tool-calling conversations (Spider 6,997, BIRD 7,896, calendar 830, targeted 210), every gold query executed; two manufacturing databases held out for testing; Artifact sft-mix-v3.1
5. **Train and test:** a rank-8 LoRA on Qwen3.8-27B, 1 epoch on CoreWeave Serverless SFT (1 h 43 min on one GPU), then databases never seen in training"""),
        chart("fig_bakeoff"),
        callout("Why value preservation decides: quality was close (COMET and chrF are translation-quality scores). Lumen "
                "translated database values ('France' → フランス), which breaks the gold SQL: the translated question no "
                "longer matches the rows. All 10,962 BIRD questions translated in ~25 min; 97.1% pass every check. "
                "Published as ronantakizawa/BIRD-SQL-Japanese on Hugging Face (CC BY-SA 4.0)."),
        note("Bake-off scores from results/translate/bakeoff.json (W&B run translation-bakeoff, WMT26 en→ja method). "
             "Counts from results/mix_v3_stats.json and data/sft_measure_v31.jsonl."),
        # 15
        # the run's headline tiles (fig_training_run), then its own curves, drawn live from the run (training_charts())
        h2("In W&B: the training run"),
        chart("fig_training_run"),
        training_charts(),
        note(f"The charts are the run's own logged data ({F.TRAINING_RUN}), drawn live by W&B: the training job on "
             "CoreWeave logged one row per step; smoothed curves show the raw values faint. GPU utilization comes from the "
             "run's system metrics. Tiles: report_figures.training_run() over the 3,984 steps; loss = mean of the first "
             "10 and the last 100 steps. The job started its first step 1 h 30 min after it was submitted (the queue and "
             "the start-up). No validation curve: the job was submitted with --no-validate (the config's val_set went "
             "unused); the held-out evaluations in Part 2 are its validation."),
        p(["Live in W&B: ", wr.Link("the training run", TRAINING_URL), " and ",
           wr.Link("its workspace view (every logged metric, GPU system metrics)", VIEWS["training"]), "."]),

        # 16
        # Part 2: the deploy decision (17), the fine-tuned 27B against gpt-oss-120b on the factory test (18) and on
        # unseen databases (19), safe automation per run (20), what the glossary (21) and the guardrail (22) add, the
        # signals on live traffic
        *part("Part 2: Evaluations and results", "The fine-tuned 27B against gpt-oss-120b, on the same questions"),
        # added: what the test questions ask about, read from the database (factory_schema())
        h2("The factory database behind the test"),
        md("""- **What the questions ask about:** a synthetic SQLite database of a manufacturer, generated for this project with fixed seeds: plants, products, machines, daily production and machine downtime. The 117 test questions and the 27 probe phrasings ask about it
- **Never in training:** besides Spider and BIRD, the training data uses a logistics database of the same shape (warehouses, goods, shipments, delivery vehicles, delays); the factory database stays out, so the test measures what carries over to a database the model was never trained on
- **How the agent reads it:** through its three tools only: list_tables, get_schema (the CREATE statement and 3 sample rows) and run_sql (read-only, at most 20 rows). Table and column names are Japanese, as in a Japanese company's own database"""),
        row_table(SCHEMA_TABLE, 5),
        note("Read from data/factory.db when the report is published (scripts/make_data.py builds it; make data). The "
             "fiscal year (年度) runs April to March."),
        # 17
        h2("Benchmark: which configuration to deploy"),
        chart("fig_benchmark"),
        callout("Deploy now: gpt-oss-120b + glossary + guardrail: 98.6% answered automatically and correctly (98.3%–99.1% "
                "over 3 runs), 1 wrong answer in 351 (0.3%), 1.1% to an analyst; $0.00082 a question, ¥2.82M a month "
                "saved (at W&B Inference prices). The untrained 27B can't automate anything at the 1% limit. The "
                "fine-tuned 27B is as accurate as gpt-oss-120b (97.7% vs 98.6%) but automates less, 88.0%: it needs all 3 "
                "samples to agree more often (three sections on)."),
        note("Share of all questions, mean of runs, guardrail on. 117 questions × 3 runs (gpt-oss without glossary: 1 run). "
             "Thresholds are chosen on the same questions, so automation is slightly optimistic."),
        p(["Live in W&B: ", wr.Link("the deploy decision's workspace view", VIEWS["deploy"]), ": the factory "
           "evaluation runs side by side, grouped by configuration (business outcome, the guardrail, latency and "
           "errors)."]),
        # 18
        h2("A fine-tuned 27B matches gpt-oss-120b at a quarter of the size"),
        chart("fig_factory_runs"),
        md("""- **A tie:** 97.7% vs 98.6%. Over the 3 runs, the fine-tuned 27B was right on 5 answers gpt-oss got wrong, and gpt-oss on 8 the 27B got wrong: McNemar p = 0.58
- **On databases it never saw:** the fine-tuned 27B is ahead on Spider dev (+6.8 points, p < 0.0001) and level on manufacturing and BIRD dev (+3.0 and +1.6, p = 0.20 and 0.29)
- **A quarter of the size, not of the cost:** 27B vs 117B parameters, but a dense 27B computes with all 27B for every token, where gpt-oss-120b uses 5.1B: 10× the price per question at W&B Inference rates (Part 3)
- **What fine-tuning added:** the same 27B untrained scores 86.0% and can't automate at the 1% limit; fine-tuned, 97.7% and 88.0%. Thinking on doesn't help the untrained 27B: 81.2% in one run, so the LoRA is trained and served without it"""),
        note("Paired McNemar test on the same questions, runs pooled (src/ja_sql/stats.py). Unseen databases: lenient "
             "scoring, one run each."),
        # 19
        h2("Unseen real databases: the fine-tuned 27B beats gpt-oss-120b on Spider dev, level on the other two"),
        chart("fig_unseen"),
        md("""- **The fine-tuned 27B vs gpt-oss-120b (paired, lenient):** manufacturing +3.0 points (p = 0.20): a tie · Spider dev +6.8 points (p < 0.0001): the 27B ahead · BIRD dev +1.6 points (p = 0.29): a tie
- **What fine-tuning added:** against the same 27B untrained, +12.7, +19.2 and +7.0 points (p < 0.0001 on each)
- **BIRD dev's 43 flagged translations,** scored on their own (the questions the translation checks flag, left out of BIRD dev above): every model scores lower than on the clean questions. Fine-tuned 27B 27.9%, gpt-oss-120b 32.6%, untrained 27B 44.2%; fine-tuned vs gpt-oss p = 0.77, too few questions to tell them apart
- **One overlap with the training data:** BIRD dev's formula_1 database (170 of its 1,480 questions) is also in Spider's training data (64 examples). Without it BIRD dev gives the same answer: +1.5 points against gpt-oss-120b (p = 0.34), +7.6 against the untrained 27B (p < 0.0001)
- **Why lenient scoring:** strict scoring counts extra columns as wrong. The fine-tuned 27B learned the benchmarks' answer format; gpt-oss and the untrained 27B didn't. Strict, on manufacturing, gpt-oss scores 30.4% and the fine-tuned 27B 52.9%; lenient (the gold rows appear in the answer), 50.7% and 53.8%. Lenient is the fair comparison, so the results above use it"""),
        callout("Fine-tuned on Spider and BIRD in Japanese, the 27B gains 7 to 19 points on every database it never saw, "
                "and beats gpt-oss-120b, 4× its size, on Spider dev; on the other two they're level."),
        note("One run per model per database (t0). Paired test = McNemar on the same questions (src/ja_sql/stats.py). "
             "Lenient = the answer's columns, in some order, reproduce the gold rows exactly (scripts/rescore_lenient.py). "
             "BIRD is machine-translated."),
        # added: comparing evaluations in Weave, only on the same test (compare_table()), and the comparison page's
        # measures for the two models (fig_compare), drawn from the same results
        h2("Comparing evaluations in Weave: only on the same test"),
        md("Weave's comparison page puts any two evaluations side by side, so it compares models only when both ran the "
           "same test with the same settings. On two different tests, the gap is the tests', not the models':"),
        row_table(COMPARE_TABLE, 3),
        chart("fig_compare"),
        p(["Live in Weave: ", wr.Link("the factory test", compare_page(COMPARE_EVALS["factory"])), " and ",
           wr.Link("Spider dev", compare_page(COMPARE_EVALS["spider"])),
           ", gpt-oss-120b against the fine-tuned 27B with Weave's own charts."]),
        md("""- **Accuracy:** on the factory test, gpt-oss-120b 99.1% and the fine-tuned 27B 95.7% in this run (98.6% vs 97.7% over 3 runs: a tie). On Spider dev, Weave's score (exact columns) puts the fine-tuned 27B 21.3 points ahead; with the answer contained, 6.8 points. Most of that gap is the benchmark's answer format, which the 27B was trained on
- **Grounded** (every number an answer states is in its query result): on the factory test, gpt-oss-120b 98.3% and the fine-tuned 27B 100%; on Spider dev, 84.3% and 87.3%. Weave's page shows 42.7% for gpt-oss-120b on the factory test: the first version of the check read the dates in its answers (2024-04-01 から 2025-03-31) as numbers. The check is fixed, and the answers logged in Weave are re-scored
- **Tokens and time:** gpt-oss-120b uses 24% more tokens a question on the factory test (17.8k vs 14.4k) and takes 9.9 s against 4.5 s. Fewer tokens don't make the fine-tuned 27B cheaper: a dense 27B costs more a token (Part 3)"""),
        note("Run 1 (t0) of each, glossary on, 3 samples a question. Answer contained: scripts/rescore_lenient.py. "
             "Grounded: every number an answer states is in its query result, years and 1 to 12 aside (answer_grounded "
             "in src/ja_sql/scorers.py), re-scored by scripts/rescore_grounded.py; the 2 gpt-oss answers still flagged "
             "state figures the final query didn't return (a rate's two counts, a ratio worked out in the answer). "
             "Tokens: input and output, all 3 samples. Weave's Cost column prices tokens from its own table, not W&B "
             "Inference's list prices, so its dollars differ from Part 3's."),
        # 20
        h2("Safe automation: gpt-oss-120b automates more in two of three runs"),
        chart("fig_safe_runs"),
        md("""- **Why the fine-tuned 27B automates less:** the 1% limit decides how much agreement an answer needs. gpt-oss-120b's 2-of-3 majorities were wrong 3 times in 57, and the guardrail blocked 2 of those (misread quarters), so it can answer on a majority. The fine-tuned 27B's were wrong 7 times in 39 in runs 1 and 2, so there it answers only when all 3 samples agree and sends every split to an analyst. In run 3 none were wrong, and it automated 100%
- **The targeted examples work:** 42 training examples where the measure named decides the table (不良数 defects, not 停止分 downtime). On 27 new phrasings the fine-tuned 27B scores 100% in all 3 runs
- **Next:** read the 58 split answers in Weave, the questions the 27B finds ambiguous, and add training examples for them"""),
        note("117 factory questions × 3 runs; the threshold is chosen per run on the same questions. Probe: "
             "data/factory_probe.jsonl."),
        # 21
        h2("The glossary is the biggest lever"),
        chart("fig_glossary"),
        note("Glossary: 6 lines in the system prompt (年度, halves, quarters, 令和, calendar year, rates)."),
        # 22
        h2("What the guardrail did"),
        chart("fig_guard_effect"),
        note("Totals over these configurations' factory runs that meet the 1% limit. Without the glossary gpt-oss misreads "
             "periods, and the guardrail is what makes it safe (0.0% → 47.9%). With the glossary it still blocked 2 "
             "wrong gpt-oss answers (misread quarters), which lets gpt-oss answer on a 2-of-3 majority: 91.7% → 98.6%. "
             "For the fine-tuned 27B it had nothing to block (88.0% either way): it stays on as the safety net."),
        # added: the signals on live traffic, what each scores and when someone looks (signals_table()), and what the
        # traffic of Dec 14 showed against the truth (every number checked in check())
        h2("Signals on live traffic: what's scored, and when someone looks"),
        p("Three signals score every turn of the assistant (agent ja-sql-analyst) in Weave's Agents view, each an LLM "
          "judge on W&B Inference (DeepSeek-V4.1-Flash); failed turns and latency need no judge. Each row: what it "
          "tracks, how it's scored, and the threshold at which someone looks."),
        row_table(SIGNALS_TABLE, 5),
        p(["Live in Weave: ", wr.Link("the Signals tab", SIGNALS_URL), " (Agents → Signals; pick a time range that "
           "includes Dec 14, 2026)."]),
        md("""- **Every turn scored:** 32 questions, the 30 traffic questions and 2 planted ones whose answer isn't in the data, each its own turn; all 3 signals scored all 32. The signals are made in code (setup_monitors.py), and signals_check.py checks every verdict against the truth: the answer key and the agent's own escalation flag
- **A hand-off rate needs its policy:** the traffic answered only when all 3 samples agreed, so 9 of the 30 traffic questions went to an analyst, under that policy's gate (30.8%, from the factory test's 17.1%). Replayed at the 2-of-3 majority the deployed configuration answers on, the same answers hand off 1 of 30, and all 8 extra hand-offs had the right answer
- **What no judge caught:** in the 4-question smoke run before the batch, a planted question about a period before the data starts (2021年度) came back as zeros for every plant, all 3 samples agreeing. No judge flagged it, not even the Traces monitor that sees the rows, and response-quality rated it 1.0. In the batch its samples split and it went to an analyst. Next: the guardrail also checks that the period is inside the data"""),
        note("Traffic: scripts/simulate_traffic.py, gpt-oss-120b + glossary + guardrail on W&B Inference, Dec 14, 2026; "
             "the truth: scripts/signals_check.py (results/signals_check.json). Gates: 2 standard errors above the "
             "factory test's rate at the same policy, as for the Automations. A signal scores only turns that end "
             "after it exists."),
        # added: a closed model on the same harness (every number checked in check())
        h2("Open vs closed: Claude Haiku 5.5 trails both open models on this harness"),
        row_table(CLOSED_TABLE, 3),
        md("""- **The same harness:** our system prompt, glossary and 3 tools, 3 samples a question, the guardrail and the scorers, unchanged; each sample is a headless Claude Code session that may use only our 3 tools. The harness was built and tuned on the open models
- **Right answers, extra columns:** Haiku adds columns to almost every answer (row counts, first and last dates, IDs), so with exact columns it scores 2.8%. With the answer contained (the gold columns among its columns), 80.1%, against 98.6% for gpt-oss-120b and 97.7% for the fine-tuned 27B (paired, p < 0.0001 against each)
- **Most of the rest is how the harness reads it:** the harness scores a sample's last query that returned rows. Haiku checks its work after answering (the list of plants, the dates' format, a grand total), so in 18.2% of its samples a right answer was followed by a check, and the check was scored. The SQL its answers state is right in 95.1% of samples; the SQL scored, in 77.1%
- **Unseen databases, the same picture** (answer contained, one run): Haiku 39.6% on manufacturing, 49.3% on Spider dev, 41.1% on BIRD dev; gpt-oss-120b 50.7%, 69.2%, 51.6%; the fine-tuned 27B 53.8%, 76.0%, 53.2% (paired, p < 0.0001 on each). It even trails the untrained 27B on Spider dev and BIRD dev (p < 0.0001). The same habits: more than asked (the top 5 for "the most", a breakdown for a total), and checks after answering
- **Safe automation 24.5%** (answer contained; 0.0% with exact columns): only answers all 3 samples agree on stay under the 1% limit, against 98.6% for gpt-oss-120b and 88.0% for the fine-tuned 27B
- **Cost and speed:** $0.0041 a question at Anthropic's list price: 5× gpt-oss-120b, half the fine-tuned 27B; 8.5 s a question (median), against 7.9 s and 4.1 s"""),
        callout("A closed model doesn't drop into a harness tuned on open models: Haiku states the right SQL 95.1% of the "
                "time, but its habits (more than asked, checks after answering) cost it the score. To compete it needs "
                "its own prompt and the answer read from the SQL it states. The open models can also be fine-tuned to "
                "the customer's format (Part 1), and their weights aren't tied to one provider."),
        note("117 factory questions × 3 runs; the unseen databases, one run each; glossary and guardrail on. Haiku runs "
             "as it ships: adaptive thinking, "
             "effort medium, its default temperature (the open models sample at 0.7); Claude Code adds a few lines of "
             "its own to our system prompt. Answer contained: scripts/rescore_lenient.py; the stated SQL (the SQL block "
             "the prompt asks for in each answer), re-scored from the Weave traces: scripts/rescore_stated.py. Cost: every "
             "token at the list price ($0.10 / $0.50 per 1M input / output), as for the open models. Paired test: "
             "McNemar on the same questions, runs pooled."),

        # 23
        # Part 3: the AI cost per question (26), why choose the fine-tuned 27B anyway, and where the money is: analyst
        # time (27)
        *part("Part 3: Business and cost"),
        # 26
        h2("AI cost: per token on W&B Inference"),
        chart("fig_cost"),
        md("""- **gpt-oss-120b + harness:** $0.00082 a question, $0.82 a month for this customer's 1,000 questions: **the cheapest**
- **The fine-tuned 27B:** $0.0081 a question, 10× gpt-oss-120b: a LoRA is billed at its base model's price, and a dense 27B reads all 27B parameters for every token, where gpt-oss-120b reads 5.1B
- **Either way the AI is a rounding error:** under $10 a month, against ¥3,000,000 of analyst time (next section)"""),
        note("W&B Inference list prices (prices.json, from the Forge pricing page): gpt-oss-120b $0.03 / $0.17 per 1M "
             "input / output tokens, Qwen3.8-27B $0.40 / $3.00. Tokens measured on the factory test: 3 samples a "
             "question, mean of 3 runs."),
        # added: the case for the fine-tuned 27B, against gpt-oss-120b (every number checked in check())
        h2("Why choose the fine-tuned 27B over gpt-oss-120b"),
        chart("fig_case"),
        md("""- **More accurate on databases it never saw:** ahead on Spider dev by 6.8 points (76.0% vs 69.2%, p < 0.0001) and level on BIRD dev and manufacturing; fine-tuning adds 7 to 19 points to the same 27B
- **Answers in the shape asked for:** it returns the columns the question asks for, where gpt-oss-120b adds columns a dashboard or report would have to strip. Strict accuracy (exact columns): 52.9% vs 30.4% on manufacturing, 75.5% vs 54.2% on Spider dev, 52.7% vs 36.6% on BIRD dev
- **Twice as fast:** a factory question takes 4.1 s (median, 3 samples in parallel) against 7.9 s. It doesn't reason before each step (0.9k output tokens a question against 2.0k), and on W&B Inference gpt-oss-120b's tool calls come back unparsed 1.5 times a question, each costing another call
- **Cheaper wherever the two are priced alike:** per question it reads 14% fewer tokens and writes 56% fewer, so the 10× gap is W&B Inference's price list, which charges 13 to 18 times more per token for Qwen3.8-27B. At OpenRouter's list prices for the two base models, its question costs $0.0017 against gpt-oss-120b's $0.0022
- **Yours to improve:** a LoRA Artifact with lineage, retrained on the customer's own questions as new mistakes show up: its 42 targeted examples cover the probe's 27 new phrasings (100% in all 3 runs), and its 58 split answers are the next round. gpt-oss-120b as used here is off the shelf: only its prompt can change"""),
        callout("gpt-oss-120b stays today's deployment: it automates more of the factory's questions (98.6% vs 88.0%) at "
                "W&B Inference's lowest price. The fine-tuned 27B is the choice when questions move to new schemas, "
                "answers feed other systems in an exact format, or speed matters, and it is the model that improves "
                "with the customer's data. Its next step: close the automation gap with fewer split answers."),
        note("Strict accuracy: one run per database. Speed and tokens: the factory test, 3 runs, 3 samples a question. "
             "Prices: W&B Inference (prices.json) and OpenRouter's list prices for the base models "
             "(prices_openrouter.json, checked Dec 12, 2026); serving the LoRA elsewhere needs a host that serves LoRA "
             "adapters at the base model's price, as W&B Inference does."),
        # 27
        h2("Cost analysis: all the money is analyst time"),
        callout("Monthly saving = today − (escalated work + wrong answers + AI cost). Today: 1,000 × 30 min × ¥6,000/h = "
                "¥3,000,000 a month."),
        chart("fig_cards"),
        md("""- **So:** a wrong answer costs 17× an escalation: when unsure, escalate, and invest in what raises safe automation (the glossary, the guardrail, fine-tuning)
- **What these numbers cost:** the training job, 1 h 43 min on Serverless SFT, about $4.60 at list price; the open models' evaluations, 10,560 questions × 3 samples on W&B Inference, $87.54 at list prices; Claude Haiku 5.5's, 3,415 questions × 3 samples through Claude Code, $18.81 at Anthropic's list prices (run on a Claude plan, not billed per token)
- **Assumptions:** all invented; measure the customer's volume and time first"""),

        # 28
        # Part 4: Forge's benefits here (30), what Forge took off my hands (31)
        *part("Part 4: Benefits of CoreWeave Forge"),
        # added: every CoreWeave tool this project used, how, and where in the code and the report
        h2("CoreWeave tools we used, and where"),
        md("""- **Serverless Inference (W&B Inference):** every open-model call in this report: the agent's 3 samples a question from gpt-oss-120b and Qwen3.8-27B, the fine-tuned LoRA called by its W&B Artifact name, and the LLM judges. *Where:* `src/ja_sql/models.py` (the models), `src/ja_sql/agent.py` (the client), `scripts/run_eval.py`; Parts 2 and 3
- **Serverless SFT, through OpenPipe ART:** the LoRA fine-tune of Qwen3.8-27B on sft-mix-v3.1, one job. *Where:* `scripts/train_sft_serverless.py`; Part 1
- **W&B runs:** every evaluation (summary metrics and a per-question table), the training run, the lenient re-scoring, the paired comparisons, and the run that holds this report's figures. *Where:* `run_eval.py`, `rescore_lenient.py`, `compare.py`; Parts 1 and 2
- **Artifacts and lineage:** the training data, the test sets, the logged results and the LoRA, which Serverless SFT stores in CoreWeave's US region; the lineage runs from the training data to the training run, the LoRA and the evaluations that loaded it. *Where:* `log_data.py`, `build_mix.py`, `extend_mix.py`, `log_results.py`; Part 1
- **Registry:** the fine-tuned LoRA in the organization's Model registry as `candidate`, not production (today's deployment is gpt-oss-120b, a catalogue model), and its training data, the unseen-database tests and the probe in the Dataset registry; each entry links to the project's version, lineage included. *Where:* `link_registry.py`
- **Reports and custom charts:** this report, built in code; every figure is a Vega-Lite custom chart over a table logged to a W&B run. *Where:* `build_deck_report.py`, `report_figures.py`
- **Saved workspace views:** the deploy decision and the training run. *Where:* `setup_workspaces.py`; the training run's view is linked in Part 1
- **Automations that prompt ARIA:** 7 regression gates on the evaluation runs (accuracy, escalations, guardrail blocks, latency, API errors, judge precision, failed runs). *Where:* `setup_alerts.py`
- **W&B MCP server:** Claude Code reads the runs and traces through the hosted server. *Where:* `.mcp.json`; `mcp_loop.py` replays the questions, with the answers in `docs/mcp_loop_output.txt`
- **Weave:** traces of every agent step (the Agents view) and the agent as a weave.Model (`agent.py`); evaluations with custom scorers (`run_eval.py`, `scorers.py`); the 年度 guardrail as a scorer (`calendar_guard.py`); three Signals and a Monitor, LLM judges on live traffic (`setup_monitors.py`, `simulate_traffic.py`, `signals_check.py`); the test questions as a Weave Dataset (`log_data.py`); analysts' feedback on answers (`app/console.py`)
- **Not used here:** Sweeps, Agent Lens, Model Distillation"""),
        p(["The code: ", wr.Link("github.com/ronantakizawa/coreweavedemo", REPO), " (scripts/ unless a path says otherwise)."]),
        # 30
        h2("How this project captured the benefits of CoreWeave Forge"),
        md("""- **One system of record:** every dataset, run, evaluation and trace connected, so you can see what changed and whether it helped. *Here:* sft-mix-v3.1 → the Serverless SFT run → its LoRA → the evaluation runs that loaded it → the Report; make report rebuilds every number from the logged results, byte for byte.
- **Confidence on your own workload:** evaluate before shipping and keep checking while it runs. *Here:* the factory test, a probe of new phrasings and 3 unseen databases; paired tests decide; 7 Automations watch for regressions and prompt ARIA.
- **Production behavior feeds the next version:** flagged traces become training data and release-gate evaluations. *Here:* a repeated mistake seen in the evaluation rows (summing downtime for defects) became 42 targeted training examples and a probe of 27 new phrasings that checks it.
- **Open to any model, framework and cloud:** connect workloads wherever they run, keep assets portable. *Here:* open-weight models (Qwen3.8-27B, gpt-oss-120b), trained on Serverless SFT and served on W&B Inference, all tracked in Forge; the LoRA is a plain PEFT file in a W&B Artifact, so it isn't tied to one server. A closed model, Claude Haiku 5.5, ran through Claude Code on the same harness, traced in the same Weave project.
- **Guardrails and agents on the same data:** scorers that block outputs; agents that read your runs. *Here:* the 年度 check runs as a Weave scorer on each draft (0 false alarms on 390 gold queries); Claude Code answered questions over the W&B MCP server.
- **No infrastructure or GPU knowledge needed:** managed fine-tuning and inference leave no GPUs to choose, no drivers and no training or serving stack to run, so any AI engineer, or a developer moving into AI, can train and serve a model with Python and an API key. *Here:* one script (train_sft_serverless.py) submitted the training data and got back a W&B run and a LoRA Artifact; the LoRA was then called by its name through the same API as every other model, with no deployment step."""),
        note("Benefits paraphrased from coreweave.com/products/coreweave-forge, the launch blog and press release (Sept 30, "
             "2026); the last one is this project's experience. My first W&B project, built and benchmarked for this demo "
             "(not run in production)."),
        # added: why a customer stays, from what builds up in the project over time
        h2("What keeps a customer on CoreWeave: what accumulates over time"),
        md("""- **The evaluation history:** every test set (their 100–150 questions, plus each mistake added later), every evaluation run, and the paired comparisons. That baseline is how they know whether a new model, prompt or provider is safe; rebuilding it elsewhere means losing the comparison with everything before
- **The improvement loop, already wired up:** analyst corrections feed versioned training data, which feeds Serverless SFT, which feeds evaluation against the baseline, which feeds a deploy decision
- **Lineage for audits:** for a customer who once restated a KPI, being able to show which data produced which model, and which evaluation approved it, is governance they would have to rebuild
- **Monitoring in place:** the traces of production answers, the Signals' and the Monitor's verdicts, the Automations and their baselines, the dashboards their analysts and managers use
- **Convenience on the inference side:** Serverless Inference serves their LoRA at the base model's price with nothing to deploy. Elsewhere they need a host that serves adapters at that price, and that isn't a given (Part 3)"""),
        # 31
        h2("What Forge took off my hands"),
        md("""- **Serverless SFT (used here):** fine-tuning with nothing to provision: register the model, submit the data, get a W&B run and a LoRA Artifact. *Here:* the job waited 1 h 30 min for its first step (jobs start in the order submitted), then trained 1 h 43 min on one GPU: about $4.60 at the list price of $2.70 per active GPU-hour.
- **Model Distillation (private preview):** Forge's version of what I built by hand: train a small open model on your task, score it head-to-head against the model you run today on your own traffic, move traffic in slices, keep the old model as a reference. *Here:* the fine-tuned 27B vs gpt-oss-120b, paired tests on the same questions, by script.
- **Serverless Inference (used here):** open models from a catalogue, pay per token, traces and evaluations attached, and a trained LoRA served by its name. *Here:* every open-model evaluation in this report, the LoRA served by its W&B artifact name with nothing to deploy: 10,560 questions × 3 samples for $87.54; at per-token prices 1,000 questions a month cost under $10.
- **Agent Lens and ARIA:** Agent Lens scores live traffic and clusters failures (CoreWeave claims 20% better failure detection). ARIA, now GA, analyzes runs and proposes the next experiment. *Here:* failure analysis by script and over MCP; the Automations already send prompts to ARIA."""),
        note("Prices and features from coreweave.com (Forge product pages, Model Distillation page, Forge launch blog), "
             "checked Dec 9, 2026."),

        # added: design decisions: the bets and what each bought, how the training data was built, which evaluation
        # results decide, then the practices behind the numbers (every number is one Parts 1 to 3 state, checked in
        # check(); the judge's calibration with the signals' checks, the training settings with the training run's)
        *part("Design decisions", "The bets this project made, and the practices behind its numbers"),
        h2("The bets: what we decided, and what each one bought"),
        md("""- **Score by running the SQL, not by asking a model:** text-to-SQL has an answer key, so every evaluation re-runs the answer's SQL and the gold SQL and compares the rows. LLM judges only watch live traffic, where there is no key, and only after a check against the key
- **Fix the cheapest thing first:** six lines of business-calendar rules in the prompt took gpt-oss-120b from 57% to 100% on 年度 questions, and from 82.1% to 99.1% overall: the project's biggest lever
- **Escalate instead of guessing:** an answer goes out only when its 3 samples agree; otherwise an analyst gets the question. With the glossary and the guardrail, gpt-oss-120b goes from 0.0% to 98.6% answered automatically and correctly, with 1 wrong answer in 351
- **A rule where a rule will do:** the 年度 guardrail is code, not a model, so it costs nothing per call. It blocked the 2 wrong answers gpt-oss-120b's 2-of-3 majorities would have sent, which is what lets it answer on a majority: 91.7% → 98.6%
- **Tools, not a schema in the prompt:** three read-only tools (list_tables, get_schema, run_sql), so the same harness serves any database and any model; Claude Haiku 5.5 got the same three over MCP
- **Fine-tune a quarter-size model, keep gpt-oss-120b deployed:** the fine-tuned 27B ties it on the factory test (97.7% vs 98.6%, p = 0.58) and leads on Spider dev (76.0% vs 69.2%), but automates less (88.0% vs 98.6%), so it waits in the registry as `candidate`
- **Decide in yen:** the threshold is the most automation that keeps wrong answers under the customer's 1% limit, because a wrong number in a report (assumed ¥50,000) costs far more than an analyst's 30 minutes (¥3,000): when unsure, escalate. ¥2.82M a month saved"""),
        callout("The pattern: an answer key for everything that can have one, the cheapest fix first, and an analyst "
                "wherever the numbers can't vouch for the answer."),
        h2("Training data: what we built, and why"),
        md("""- **Japanese written by people where it exists, our own translation where it doesn't:** Spider in MultiSpider's human Japanese (6,997 examples), BIRD in our translation (7,896). The translator was picked by a bake-off on Spider dev against human Japanese, where keeping database values as they are decides: a translated value breaks the gold SQL
- **Every example is an episode of the real harness:** list_tables, get_schema, run_sql with the gold SQL, then the answer, written by our code with the real tool outputs, every gold query executed, under the system prompt and glossary of every request. The model learns the loop it's served in
- **Teach the calendar on another database:** 166 fiscal-calendar examples on a synthetic logistics database shaped like the factory's, never the factory database itself, so the test measures what carries over
- **Fix observed mistakes with targeted data:** the evaluations showed downtime summed when a question asked for defects, so 42 examples where the measure named decides the table; a probe of 27 new phrasings checks them: 100% in all 3 runs. Both small sets appear 5 times each (1,040 of the 15,933 examples)
- **One run, no sweep:** Serverless SFT fixes the LoRA's rank at 8 for this model; the rest stayed untuned (peak learning rate 2e-4 with cosine decay, batch 4, 1 epoch: 1 h 43 min, about $4.60), so the effort went into the data. Thinking off: it didn't help the untrained 27B (81.2% in one run with it, 86.0% without)
- **The bet on a dense 27B, and its price:** served as a LoRA at its base model's price with nothing to deploy, but it reads all 27B parameters for every token, so a question costs 10× gpt-oss-120b's; next time, a 3B-active base model"""),
        h2("Evaluation: which results decide"),
        md("""- **The deciding number is safe automation, not accuracy:** the share answered automatically and right, with wrong answers under the customer's 1% limit, because that is what saves analyst time. Accuracy can tie while automation doesn't: the fine-tuned 27B is 97.7% accurate and automates 88.0%, gpt-oss-120b 98.6% and 98.6%, Claude Haiku 5.5 80.1% and 24.5% (answer contained)
- **Right means the same rows, by a rule stated per test:** the answer's SQL runs and its rows are compared with the gold SQL's, never the SQL text. Exact columns on the factory test, where the customer's format matters; "answer contained" on public benchmarks with other answer conventions: on manufacturing, gpt-oss-120b scores 30.4% with exact columns and 50.7% with the answer contained
- **Three runs and a paired test before calling a winner:** the fine-tuned 27B's safe automation was 82.9%, 81.2% and 100.0% over its 3 runs, so the report shows means. McNemar on the same questions decides a gap: 97.7% vs 98.6% is p = 0.58, a tie; Spider dev's 6.8 points are p < 0.0001
- **Tests the model never trained on, of three kinds:** the factory database, three real databases held out of training, and a probe for each fix. The one overlap found, BIRD dev's formula_1 (in Spider's training data), was taken out and the result held
- **Categories show where to act:** off the shelf, gpt-oss-120b got 57% of 年度 and 75% of 四半期 questions right, which pointed at the glossary, the biggest lever
- **What's optimistic, said so:** the threshold is chosen on the same questions it's scored on, so automation reads slightly high; next, choose on run 1 and report on runs 2 and 3"""),
        h2("The practices: how the numbers were kept honest"),
        md("""- **One serving stack:** every open-model number ran on W&B Inference and is priced at its list prices, so accuracy, speed and cost compare like for like
- **Compare evaluations only on the same test:** Weave's comparison page puts any two evaluations side by side; on two different tests the gap is the tests', not the models' (Part 2)
- **Check a judge against the truth before trusting it:** the likely-wrong judge first ran on 351 factory answers with the answer key: 0 false alarms on 329 right answers, 4 of 22 wrong ones caught. So a flag means "look", and the vote and the guardrail stay the gate
- **Thresholds from measurements:** each alert sits about two standard errors from what the evaluations measured (setup_alerts.py, signals_check.py), not at a round number picked in advance
- **Numbers recomputed before publishing:** check() recomputes the evaluation results this report states from the logged files and stops the build on any difference; W&B draws every chart from a logged table; `make report` repeats the check from a fresh clone, the results versioned as a W&B Artifact and a GitHub release"""),
        note("The judge's calibration: results/monitor_calibration_DeepSeek-V4.1-Flash.json (setup_monitors.py "
             "--calibrate), the first factory run of gpt-oss-120b, the fine-tuned 27B and the untrained 27B."),

        # 32
        # Final remarks: next steps (34), then the closing slide (35)
        *part("Final Remarks", "Next steps"),
        # 34
        h2("What we'd do next"),
        md("""- **More evaluation:** even with no wrong answers, 117 questions only bound the wrong rate at ~3%; showing 1% needs ~380 with no errors; start with 50–100 questions the customer's staff write
- **Choose thresholds on other questions:** choose on run 1, report on runs 2 and 3
- **Start on the customer's questions:** draft-for-analyst mode on a new database until an evaluation on their own questions meets the limit
- **A cheaper fine-tuned model:** the same data on a 3B-active model (Qwen3.6-35B-A3B, also on Serverless SFT), to bring the cost per question near gpt-oss-120b's
- **Fewer split answers:** training examples for the questions where the 27B's samples disagree (Weave shows them)
- **A second look at the closed model:** score the SQL each answer states, and give Haiku a prompt of its own (exact columns, end on the answer query)
- **Production:** gpt-oss-120b on Serverless Inference with the harness on every answer (the fine-tuned LoRA once it automates as much), Agent Lens scoring live traffic, corrected escalations back into training data
- **Scale:** Serverless SFT for the next models; on a customer's own GPUs, the same training multi-node on SUNK"""),
        # 35
        *part("Thank you!"),
        p("Ronan Takizawa"),
        p("W&B Demo Project"),

        # added: the agent's three tools, where the data comes from (fig_data_sources), how an answer is scored
        # (SCORING_RULES) and the libraries behind the report with the versions in requirements.lock
        *part("Appendix"),
        h2("The agent's three tools"),
        md("""- **list_tables():** no arguments; returns the database's table names
- **get_schema(table):** the table's CREATE statement and 3 sample rows, so the model sees the columns and what the values look like (date formats, category labels). A name that doesn't exist returns an error that points back to list_tables
- **run_sql(sql):** runs a SELECT read-only (the file opens read-only and SQLite refuses anything but reads), stopped after 10 s; returns the columns, at most 20 rows and the row count (counted up to 200). An SQL error comes back as text, so the model can fix its query and try again
- **Nothing else:** the prompt holds no schema, so the model looks everything up through these three. The same three serve every model (Claude Haiku 5.5 got them over MCP) and appear in every training example"""),
        note("Defined in src/ja_sql/agent.py (TOOLS, execute_tool); run_sql's guard is src/ja_sql/sqlcheck.py."),
        h2("Where the training and test data come from"),
        chart("fig_data_sources"),
        md("""- **Synthetic, generated by our code:** the fiscal-calendar (166 examples, each × 5) and targeted (42 × 5) examples, 1,040 of the 15,933 training examples (6.5%): our invented logistics database, with template questions and their SQL. The factory test (117 questions) is synthetic too, on our invented manufacturer's database, which no training example uses
- **Public, Japanese by people:** Spider's public databases, with questions and SQL written by people and MultiSpider's human Japanese: Spider's training examples and the 981-question Spider dev test
- **Public, our machine translation:** BIRD's public databases, with questions and SQL written by people, translated into Japanese with Qingqiu-MT-9B: BIRD's training examples and three tests: BIRD dev (1,480 questions), manufacturing (560, on two BIRD databases kept out of training) and the 43 BIRD dev questions whose translations the checks flagged
- **Every training example is a scripted episode:** list_tables, get_schema, run_sql with the correct SQL, then an answer, written by our code with the real tool outputs. A model wrote none of it except BIRD's translated questions"""),
        note("Counts from results/mix_v3_stats.json, data/sft_measure_v31.jsonl and the test sets in data/ "
             "(report_figures.data_sources). × 5: the training data holds each of those examples 5 times."),
        h2("How an answer is scored against the gold SQL"),
        p("Both queries run again on the read-only database, and their results are compared, never the SQL text. "
          "Each rule accepts more than the one before."),
        row_table(SCORING_TABLE, 3),
        md("""- **Under every rule:** an answer without SQL, or whose SQL fails, is wrong; floats compare to 4 decimals, and 1 equals 1.0
- **Row order** counts only for ordered questions: the factory's top-k questions, and on Spider and BIRD a gold query with ORDER BY"""),
        note("Defined in src/ja_sql/sqlcheck.py. run_eval.py scores with scorers.execution_accuracy; the vote uses "
             "sqlcheck.results_agree."),
        h2("Libraries behind this report"),
        md("""- **W&B:** wandb 0.31.3 (runs, Artifacts, Automations, the public API), weave 0.54.1 (traces, evaluations, scorers, the Monitor), wandb-workspaces 0.4.14 (this report and the saved views, in code)
- **Training:** openpipe-art 0.5.24 (the Serverless SFT job)
- **Model calls:** openai 2.54.0 (the OpenAI-compatible client for W&B Inference); httpx 0.29.0 (the MCP client and W&B GraphQL calls); Claude Code 2.1.346 (the CLI that runs Claude Haiku 5.5's samples, headless)
- **SQL:** sqlite3 from Python's standard library (the databases and every query); sqlglot 30.39.0 (parsing SQL to build the training mix)
- **Data:** datasets 5.2.0, huggingface-hub 2.6.0 and pyarrow 26.0.1 (Hugging Face downloads and the BIRD-SQL-Japanese dataset); gdown 6.5.2 (the Spider databases from Google Drive)
- **Translation bake-off:** unbabel-comet (COMET) and sacrebleu (chrF), in an environment of their own
- **Statistics:** McNemar's test and the Wilson intervals are this project's own code (src/ja_sql/stats.py, on Python's math and random)
- **Tooling:** Python 3.12, uv 0.9.7 (environments), ruff (lint), python-dotenv 1.2.4 (settings from .env), GitHub Actions (the offline tests)"""),
        note("Every package with its exact version, dependencies included: requirements.lock in the repository."),
    ]


def save(new_blocks: list) -> str:
    """Update the project's report in place (same report ID), or create it."""
    import wandb
    import wandb_workspaces.reports.v2 as wr
    # the project's reports with this title or an earlier one
    existing = [r for r in wandb.Api(timeout=60).reports(f"{ENTITY}/{PROJECT}")
                if r.display_name in (TITLE, *OLD_TITLES)]
    if existing:
        # load the latest of them as an editable report and replace its content: report.save() keeps its ID and URL
        report = wr.Report.from_url(max(existing, key=lambda r: r.updated_at).url)
        report.title, report.description, report.width, report.blocks = TITLE, DESCRIPTION, WIDTH, new_blocks
    else:
        report = wr.Report(project=PROJECT, entity=ENTITY, title=TITLE, description=DESCRIPTION, width=WIDTH,
                           blocks=new_blocks)
    report.save()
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
    args = ap.parse_args()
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
        if args.dump and have_results:
            F.dump(F.draw_all(F.numbers()), args.dump)
            print("wrote", args.dump)
        return
    require_entity()  # stops with a message when WANDB_ENTITY isn't set
    import wandb
    api = wandb.Api(timeout=120)
    # the training run's numbers, which check() and the figures read
    (RESULTS / "training_run.json").write_text(json.dumps(F.training_run(api, ENTITY, PROJECT), indent=1))
    data = ROOT / "artifacts" / f"{F.TRAINING_DATA}:v0"  # the training rows the report shows come from this copy
    if not (data / "sft_mix_v31.jsonl").exists():  # downloaded once, then reused
        api.artifact(f"{ENTITY}/{PROJECT}/{F.TRAINING_DATA}:v0", type="dataset").download(root=str(data))
    if len(F.training_rows()) != 3:
        raise SystemExit(f"expected 3 training rows from {data}")
    check()  # again, now with this training run's numbers
    figs = F.draw_all(F.numbers())
    if args.dump:
        F.dump(figs, args.dump)
    preset = ensure_preset(api)
    print("preset:", preset)
    rows = F.training_rows()
    fig_run = log_figures(figs, rows, factory_schema(), closed_table(), compare_table(), signals_table(),
                          resume=args.figures_run)
    # every table the report shows must be on the server before the report points at it
    wait_for_tables(fig_run, sorted(figs) + [ROW_TABLE.format(r["source"]) for r in rows]
                    + [SCHEMA_TABLE, CLOSED_TABLE, COMPARE_TABLE, SIGNALS_TABLE, SCORING_TABLE])
    print("report:", save(blocks(fig_run, preset)))


if __name__ == "__main__":
    main()
