"""The W&B Report, the one the demo is presented from: the deck's story from the agenda to "Thank you!", in order.

One section per slide, under the slide's title. Text is written out as short bullets. Every diagram and chart is
drawn by W&B itself: report_figures.py turns the logged results into shapes, this script logs them as tables to the
W&B run report-figures, and each panel draws one table with a custom-chart preset (a Vega-Lite spec). The training
section is the training run's own data: W&B draws its logged curves live from the run (CoreWeave Serverless SFT), three
rows of its training data, as the model saw them, are W&B tables logged to the same run as the figures (straight from
the dataset Artifact), and the lineage links open the live graph from the data to the run, the LoRA and its
evaluations. The report shows one fine-tuned model and its one training run.

The text's numbers are written in, so check() first recomputes them from the logged results (results/,
results/lenient/, results/training_run.json, results/gpu_telemetry/) and refuses to publish if any differ; the charts
are computed from the same results. The full analysis, with every number rebuilt from the results, is results/report.md (make report).

Usage:
  python scripts/build_deck_report.py --dry-run            # check the numbers, build the blocks; no W&B calls
  python scripts/build_deck_report.py --dry-run --dump F   # also write every figure's shapes to F for a preview
  python scripts/build_deck_report.py                      # fetch the training run, log the figures, publish
  python scripts/build_deck_report.py --figures-run ID     # the same, updating that figures run instead of a new one
Preview a dump: report_figures.py --render F --out DIR (needs vl-convert-python; see report_figures.preview).
Publishing updates the project's report in place (same report ID).
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from _common import ENTITY, PROJECT, RESULTS, ROOT, read_jsonl, require_entity

sys.path.insert(0, str(ROOT / "src"))
import report_figures as F  # noqa: E402 - the figures, and the names of the run and results the report shows

TITLE ="A Japanese analytics assistant that answers safely and runs cheaply"
OLD_TITLES = ("Japanese analytics assistant: benchmark experiments report",)
DESCRIPTION = "W&B Demo Project · Ronan Takizawa"
WIDTH = "fixed"
FORGE = "https://forge.coreweave.com"
VIEWS = {"training": f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql?nw=b1xa863acmf"}
# The training data's lineage page. A report artifact block opens on its Overview tab whatever tab it's given, so the
# report links straight to the lineage tab instead.
LINEAGE = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/artifacts/dataset/sft-mix-v3.1/v0/lineage"
# The LoRA's lineage: the training data → the Serverless SFT run → the LoRA → the evaluation runs that loaded it
LORA_LINEAGE = f"{FORGE}/wandb/ronantakizawa-demo/ja-text2sql/artifacts/lora/ja-sql-qwen38-27b/v1/lineage"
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
S31, BIG, BASE = F.FT_RUNS, F.BIG_RUNS, F.BASE_RUNS
# Lenient accuracy on the databases never seen in training (base 27B, fine-tuned 27B, gpt-oss), and the share right
# when the 3 samples agree there (fine-tuned 27B, gpt-oss): the numbers the text states
UNSEEN = {"manufacturing_ja": [42.7, 53.8, 50.4], "spider_dev_ja": [57.4, 74.7, 68.8], "bird_dev_ja": [47.4, 54.2, 51.4]}
UNSEEN_AGREED = [80.0, 76.5]
# Panel height for a figure: report panel grids use 32 px rows with 16 px gaps; a figure is drawn to fill an assumed
# ~1,000 px wide panel, plus ~44 px for the panel's title bar.
PANEL_PX, CHROME_PX, ROW_PX = 1000, 44, 48


def check() -> None:
    """The numbers written into the text, recomputed from the logged results; exits if any differ."""
    from ja_sql.business import load_assumptions, summarize
    from ja_sql.serving import load_gpu_price
    from ja_sql.stats import mcnemar_exact

    def rows(name: str) -> list[dict]:
        return read_jsonl(RESULTS / f"{name}.jsonl")

    def acc(recs: list[dict]) -> float:
        return 100 * sum(r["correct"] for r in recs) / len(recs)

    a = load_assumptions(ROOT / "business_assumptions.json")
    safe = lambda name: 100 * summarize(rows(name), a, guard="mismatch")["chosen"]["automation_rate"]  # noqa: E731
    pct = 0.05  # the text shows one decimal
    checks = [("factory accuracy, fine-tuned 27B runs", [94.0, 93.2, 95.7], [acc(rows(f"{S31}_t{t}")) for t in range(3)],
               pct),
              ("factory accuracy, gpt-oss runs", [94.9, 93.2, 94.9], [acc(rows(f"{BIG}_t{t}")) for t in range(3)], pct),
              ("factory accuracy, means: fine-tuned 27B, gpt-oss, base 27B", [94.3, 94.3, 88.3],
               [sum(acc(rows(f"{m}_t{t}")) for t in range(3)) / 3 for m in (S31, BIG, BASE)], pct),
              ("factory accuracy, base 27B with thinking (1 run)", [82.9], [acc(rows(f"{F.THINK_RUNS}_t0"))], pct),
              ("probe accuracy, fine-tuned 27B runs", [100.0, 100.0, 100.0],
               [acc(rows(f"{S31}-factory_probe_t{t}")) for t in range(3)], pct),
              ("safe automation, fine-tuned 27B runs", [82.1, 81.2, 80.3], [safe(f"{S31}_t{t}") for t in range(3)], pct),
              ("safe automation, gpt-oss runs", [89.7, 90.6, 88.9], [safe(f"{BIG}_t{t}") for t in range(3)], pct),
              ("safe automation, base 27B runs", [0.0, 0.0, 0.0], [safe(f"{BASE}_t{t}") for t in range(3)], pct),
              ("safe automation, means: fine-tuned 27B, gpt-oss", [81.2, 89.7],
               [sum(safe(f"{m}_t{t}") for t in range(3)) / 3 for m in (S31, BIG)], pct)]
    unseen_p, ahead = {}, {}  # the fine-tuned 27B against gpt-oss and the base 27B: paired lenient p, points ahead
    for split, want in UNSEEN.items():
        ok = {m: {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{m}-{split}_t0.jsonl")}
              for m in (BASE, S31, BIG)}
        got = {m: 100 * sum(ok[m].values()) / len(ok[m]) for m in (BASE, S31, BIG)}
        checks.append((f"lenient {split}: base 27B, fine-tuned 27B, gpt-oss", want, [got[m] for m in (BASE, S31, BIG)],
                       pct))
        ids = sorted(ok[S31])
        unseen_p[split] = [mcnemar_exact([ok[o][i] for i in ids], [ok[S31][i] for i in ids])["p_value"]
                           for o in (BIG, BASE)]
        ahead[split] = [got[S31] - got[o] for o in (BIG, BASE)]
    flagged = {m: {r["id"]: r["correct"] for r in read_jsonl(RESULTS / "lenient" / f"{m}-bird_dev_ja_flagged_t0.jsonl")}
               for m in (BASE, S31, BIG)}
    ids = sorted(flagged[S31])
    checks += [("flagged BIRD dev: questions; lenient base 27B, fine-tuned 27B, gpt-oss", [43, 39.5, 25.6, 34.9],
                [len(ids)] + [100 * sum(flagged[m].values()) / len(flagged[m]) for m in (BASE, S31, BIG)], pct),
               ("flagged BIRD dev, paired p: fine-tuned 27B vs gpt-oss", [0.45],
                [mcnemar_exact([flagged[BIG][i] for i in ids], [flagged[S31][i] for i in ids])["p_value"]], 0.005)]
    strict = {m: acc(rows(f"{m}-manufacturing_ja_t0")) for m in (BIG, S31)}
    checks += [("unseen, points the fine-tuned 27B is ahead of gpt-oss: manufacturing, Spider dev, BIRD dev",
                [3.4, 5.9, 2.8], [ahead[s][0] for s in UNSEEN], pct),
               ("unseen, points the fine-tuned 27B is ahead of the base 27B: manufacturing, Spider dev, BIRD dev",
                [11.1, 17.3, 6.8], [ahead[s][1] for s in UNSEEN], pct),
               ("strict manufacturing: gpt-oss, fine-tuned 27B", [32.0, 52.9], [strict[BIG], strict[S31]], pct),
               ("unseen, paired p, fine-tuned 27B vs gpt-oss: manufacturing", [0.15],
                [unseen_p["manufacturing_ja"][0]], 0.005),
               ("unseen, paired p, fine-tuned 27B vs gpt-oss: Spider dev, BIRD dev", [0.0002, 0.046],
                [unseen_p[s][0] for s in ("spider_dev_ja", "bird_dev_ja")], 0.0005),
               ("unseen, paired p, fine-tuned 27B vs base 27B: all below 0.0001", [0, 0, 0],
                [unseen_p[s][1] for s in UNSEEN], 0.0001)]
    big, small = [], []
    for t in range(3):
        b = {r["id"]: r["correct"] for r in rows(f"{BIG}_t{t}")}
        s = {r["id"]: r["correct"] for r in rows(f"{S31}_t{t}")}
        big += [b[i] for i in sorted(b)]
        small += [s[i] for i in sorted(b)]
    m = mcnemar_exact(big, small)
    checks.append(("factory, runs pooled: only the fine-tuned 27B right, only gpt-oss right; p", [20, 20, 1.0],
                   [m["only_b"], m["only_a"], m["p_value"]], 0.005))
    cost = {k: sum(r["cost_usd"] for t in range(3) for r in rows(f"{k}_t{t}")) / (3 * len(rows(f"{k}_t0")))
            for k in (BIG, S31)}
    checks += [("AI cost per question, $: gpt-oss, fine-tuned 27B", [0.00075, 0.0081], [cost[BIG], cost[S31]], 0.00005),
               ("AI cost per question: the fine-tuned 27B's multiple of gpt-oss", [11], [cost[S31] / cost[BIG]], 0.5)]
    run_file = RESULTS / "training_run.json"  # written when publishing (report_figures.training_run)
    if run_file.exists():
        run = json.loads(run_file.read_text())
        checks.append(("training run: steps, LoRA rank, minutes training, minutes from submission to the first step",
                       [3984, 8, 103, 90], [run["steps"], run["lora_r"], round(run["wall_s"] / 60),
                                            round(run["to_first_step_s"] / 60)], 0))
        checks.append(("training at the Serverless SFT list price ($2.70 per active GPU-hour), $", [4.60],
                       [2.70 * run["wall_s"] / 3600], 0.05))
    # GPU spend at the GPU vendor: how long the VMs ran, from their GPU telemetry (a sample every ~20 s while a VM
    # runs; a gap over 5 minutes means it was stopped)
    spans: dict[str, list[list[float]]] = {}
    with open(RESULTS / "gpu_telemetry" / "nebius_dcgm.csv", newline="") as fh:
        for vm, t in sorted({(r["vm"], float(r["unix"])) for r in csv.DictReader(fh)}):
            s = spans.setdefault(vm, [])
            if s and t - s[-1][1] <= 300:
                s[-1][1] = t
            else:
                s.append([t, t])
    gpu_h = sum(b - a for s in spans.values() for a, b in s) / 3600
    h200 = load_gpu_price(ROOT / "gpu_prices.json", "nebius-h200-on-demand")
    checks += [("GPU spend: H200-hours the VMs ran, $ at the on-demand price", [17, 92], [gpu_h, h200 * gpu_h], 0.5),
               ("GPU spend: the H200's on-demand price, $ per hour", [5.40], [h200], 0.005)]

    def agreed(r: dict) -> bool:  # all 3 samples returned the same rows, with SQL: decide()'s condition to answer
        return r.get("confidence", 0.0) >= 1 - 1e-3 and bool(r.get("sql"))

    def acc_where(recs: list[dict], keep) -> float:
        return acc([r for r in recs if keep(r)])

    factory = {m: [r for t in range(3) for r in rows(f"{m}_t{t}")] for m in (S31, BIG)}
    unseen = {m: [r for s in ("manufacturing_ja", "spider_dev_ja", "bird_dev_ja")
                  for r in read_jsonl(RESULTS / "lenient" / f"{m}-{s}_t0.jsonl")] for m in (S31, BIG)}
    no_g, with_g = rows("vllm-gpt-oss-120b-n3_t0"), rows(f"{BIG}_t0")

    def by_cat(recs: list[dict], category: str) -> float:
        return acc([r for r in recs if r["category"] == category])

    mix = json.loads((RESULTS / "mix_v3_stats.json").read_text())
    targeted = len(read_jsonl(ROOT / "data" / "sft_measure_v31.jsonl"))
    minutes = a["analyst_minutes_per_question"]
    checks += [("factory, right when the samples agree / disagree: fine-tuned 27B, gpt-oss", [99.3, 71.9, 100.0, 44.4],
                [acc_where(factory[m], f) for m in (S31, BIG) for f in (agreed, lambda r: not agreed(r))], pct),
               ("unseen databases, right when the samples agree: fine-tuned 27B, gpt-oss", UNSEEN_AGREED,
                [acc_where(unseen[m], agreed) for m in (S31, BIG)], pct),
               ("factory, answers where the samples disagree, of 351: fine-tuned 27B, gpt-oss", [64, 36],
                [sum(not agreed(r) for r in factory[m]) for m in (S31, BIG)], 0),
               ("glossary, gpt-oss: 年度 and 四半期 right without it, 年度 with it", [43, 64, 100],
                [by_cat(no_g, "fiscal_year"), by_cat(no_g, "quarter"), by_cat(with_g, "fiscal_year")], 0.5),
               ("glossary, gpt-oss: accuracy without, with", [72.6, 94.9], [acc(no_g), acc(with_g)], pct),
               ("an escalation: analyst minutes, yen", [30, 3000], [minutes, minutes / 60 * a["analyst_yen_per_hour"]],
                0),
               ("training data: Spider, BIRD, calendar, targeted × 5, total", [6997, 7896, 830, 210, 15933],
                [mix["spider/kept"], mix["bird/kept"], mix["calendar/kept"], 5 * targeted,
                 mix["train_examples"] + 5 * targeted], 0)]
    bad =[(label, want, [round(g, 4) for g in got]) for label, want, got, tol in checks
           if any(w is None or abs(g - w) > tol + 1e-9 for g, w in zip(got, want))]  # None: not filled in yet
    if bad:
        raise SystemExit("the report's numbers differ from the results:\n" + "\n".join(f"  {b}" for b in bad))
    print(f"check: the report's numbers match the logged results ({len(checks)} groups)")


def preset_name() -> str:
    """The custom-chart preset's name, versioned by the spec, so a changed spec gets a new preset."""
    from report_figures import spec
    return "report-figure-" + hashlib.sha256(json.dumps(spec(), sort_keys=True).encode()).hexdigest()[:8]


def ensure_preset(api) -> str:
    from report_figures import spec
    name = preset_name()
    try:
        return api.create_custom_chart(entity=ENTITY, name=name, display_name=f"Report figure ({name[-8:]})",
                                       spec_type="vega2", access="public", spec=json.dumps(spec()))
    except Exception as e:  # noqa: BLE001 - the same spec was saved before: reuse it
        # Forge reports a re-saved preset as a database "Duplicate entry"; other W&B servers say it already exists
        if not any(s in str(e).lower() for s in ("exist", "already", "duplicate entry")):
            raise
        return f"{ENTITY}/{name}"


def log_figures(figs: dict, rows: list[dict], resume: str | None = None) -> str:
    """Log each figure as a table in the run's summary, where the report's charts read it (summaryTable): logging
    a table to the history doesn't put it in the summary. The training rows go in as tables of their own, one turn a
    line, which the report shows as W&B table panels. With resume, update that run instead of starting one."""
    import wandb
    from report_figures import COLUMNS, ROW_COLUMNS
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="report-figures", name="report-figures",
                     id=resume, resume="must" if resume else None,
                     config={"figures": sorted(figs), "drawn_by": "scripts/report_figures.py", "preset": preset_name()})
    run.summary.update({k: wandb.Table(columns=COLUMNS, data=f.table()) for k, f in figs.items()})
    run.summary.update({ROW_TABLE.format(r["source"]): wandb.Table(columns=ROW_COLUMNS, data=r["turns"]) for r in rows})
    run.finish()
    return run.id


def wait_for_tables(run_id: str, keys: list[str], timeout_s: int = 600) -> None:
    """The panels read each table from the run's summary on the server, which catches up a few minutes after the run
    ends; don't publish a report whose figures would be empty."""
    import time

    import wandb
    deadline = time.monotonic() + timeout_s
    while True:
        have = set(wandb.Api(timeout=60).run(f"{ENTITY}/{PROJECT}/{run_id}").summary.keys())
        missing = sorted(set(keys) - have)
        if not missing:
            return
        if time.monotonic() > deadline:
            raise SystemExit(f"run {run_id}: these tables never reached the summary: {missing}")
        print(f"waiting for {len(missing)} tables in the run summary ...")
        time.sleep(15)


def blocks(fig_run: str, preset: str) -> list:
    import wandb_workspaces.reports.v2 as wr
    from report_figures import COLUMNS, SIZES
    E, P = ENTITY, PROJECT
    h1, h2, p, callout = wr.H1, wr.H2, wr.P, wr.CalloutBlock

    def md(text: str):  # escape $ and ~ so they print as written (no inline math, no strikethrough)
        return wr.MarkdownBlock(text.replace("$", "\\$").replace("~", "\\~"))

    def note(text: str):  # the slide's footnote
        return md(f"*{text}*")

    def chart(key: str):
        w, h = SIZES[key]
        rows = math.ceil((PANEL_PX * h / w + CHROME_PX + 16) / ROW_PX)
        panel = wr.CustomChart(query={"summaryTable": {"tableKey": key}}, chart_name=preset,
                               chart_fields={c: c for c in COLUMNS}, chart_strings={},
                               layout=wr.Layout(x=0, y=0, w=24, h=rows))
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
        smooth = {"smoothing_factor": 0.8, "smoothing_type": "exponential", "smoothing_show_original": True}
        plots = [("Training loss", "sft/loss/train", smooth), ("Learning rate", "sft/loss/learning_rate", {}),
                 ("Gradient norm", "sft/loss/grad_norm", smooth),
                 ("Tokens per second", "sft/throughput/train_logical_tok_per_s", smooth),
                 ("Peak GPU memory (bytes)", "sft/pipeline/peak_memory_bytes", {})]
        panels = [wr.LinePlot(title=t, x="sft/gradient_step", y=[k], **kw,
                              layout=wr.Layout(x=8 * (i % 3), y=6 * (i // 3), w=8, h=6))
                  for i, (t, k, kw) in enumerate(plots)]
        panels.append(wr.LinePlot(title="GPU utilization (%)", x="WallTime", metric_regex=r"^system[./]gpu\.0\.gpu/",
                                  layout=wr.Layout(x=16, y=6, w=8, h=6)))
        return wr.PanelGrid(runsets=[wr.Runset(E, P, "Training run", filters=f"ID == '{F.TRAINING_RUN}'")],
                            panels=panels, hide_run_sets=True)

    def row_table(key: str, turns: int):
        """A training row's table (one turn a line) as a W&B table panel over the figures run, tall enough for its
        turns."""
        h = min(14, max(8, math.ceil((34 * turns + 120) / ROW_PX)))
        return wr.PanelGrid(runsets=[wr.Runset(E, P, "Report figures", query="",
                                               filters=f"Metric('ID') == '{fig_run}'")],
                            panels=[wr.WeavePanelSummaryTable(table_name=key, layout=wr.Layout(x=0, y=0, w=24, h=h))],
                            hide_run_sets=True)

    def training_row_tables() -> list:
        """Three rows of the training data as the model saw them, straight from the dataset Artifact, each a W&B table
        of its turns: the tool definitions, the system prompt, the question, every tool call and result, the answer."""
        rows = F.training_rows()
        if not rows:
            return [md("*Three rows of the training data appear here when the dataset Artifact is downloaded "
                       "(publishing does).*")]
        source = {"spider": "Spider (MultiSpider's Japanese)", "bird": "BIRD (our Japanese)",
                  "calendar": "Fiscal-calendar example"}
        out = [md(f"**Three rows of sft-mix-v3.1, as the model saw them** ([all 15,933 rows]({DATA_FILES})): every "
                  "turn in order, from the tool definitions and the system prompt to the answer.")]
        for r in rows:
            out += [md(f"**{source[r['source']]}**, database `{r['db']}`: 「{r['question']}」 ({GLOSS[r['question']]})"),
                    row_table(ROW_TABLE.format(r["source"]), len(r["turns"]))]
        return out

    return [
        # 2
        h2("Agenda"),
        md("""1. **Project overview:** the business problem and why this project
2. **Part 1: The agent and the fine-tuned model:** the training architecture, the harness (the glossary, the 3-sample vote, the 年度 guardrail), the training run on CoreWeave Serverless SFT
3. **Part 2: Evaluations and results:** the fine-tuned 27B vs gpt-oss-120b, unseen databases, what the harness adds
4. **Part 3: Business and cost:** the AI cost per question at W&B Inference prices, where the money is
5. **Part 4: Benefits of CoreWeave Forge:** the Forge AI loop in this project, and what Forge would take off my hands
6. **Final remarks:** next steps"""),

        *part("Project overview"),
        # 3
        h2("A Japanese analytics assistant, built with W&B"),
        md("""- **Build:** a tool-calling agent that answers Japanese questions by running SQL on SQLite; a synthetic factory database (evaluation only) and a logistics database (training only)
- **Evaluate:** Weave evaluations of 117 held-out questions, 3 runs each, scored by executing the SQL; measured as safe automation and monthly saving
- **Guard:** escalate (hand the question to an analyst instead of answering) when the 3 samples disagree, or when they agree on the wrong 年度 period (the 年度 guardrail)
- **Train:** a LoRA on Qwen3.8-27B with CoreWeave Serverless SFT, nothing to provision; the run's loss, throughput and GPU metrics in W&B Models, the data and the LoRA as Artifacts
- **Result:** the fine-tuned 27B (a quarter of the size) ties gpt-oss-120b on the factory questions, 94.3% each; fine-tuning takes the same 27B from 88.3% and no safe automation to 81.2% answered automatically and correctly. gpt-oss-120b still automates more (89.7%), at 1/11 of the cost per question
- **Harness:** the glossary, a 3-sample vote and the 年度 guardrail take gpt-oss-120b from 0.0% to 89.7% answered automatically and correctly, with 0 wrong
- **Real data:** on databases never seen in training, the fine-tuned 27B is ahead of gpt-oss-120b on Spider dev (74.7% vs 68.8%) and BIRD dev (54.2% vs 51.4%), and level on manufacturing (53.8% vs 50.4%)"""),
        # 4
        h2("Why this project: trust, time and cost"),
        md("""- **Today:** plant managers ask analysts and wait days: 1,000 questions × 30 min × ¥6,000/h = ¥3,000,000 a month
- **Risk:** a wrong number in a management report: assumed ¥50,000 each; at most 1% of questions
- **Why generic models fail:** Japanese business questions use their own calendar. 年度 (nendo) is the fiscal year, April to March, so 「2025年度」 means April 2025 to March 2026, not calendar 2025; add its halves (上期/下期), its quarters (四半期), era years (令和) and Japanese table names
- **Execution gives the answer key:** text-to-SQL can be scored exactly by running the query, so the evaluation is trustworthy
- **Same question, misread period, wrong number:** 「2025年度上期」 read right (April to September) gives **842** defects; read as January to June, 907. The gap is 65 (8%), and both queries run without error and look plausible."""),
        callout("Off the shelf, gpt-oss-120b gets 43% of 年度 and 64% of 四半期 questions right."),
        # 6
        h2("The four parts"),
        md("""1. **Part 1:** The agent and the fine-tuned model
2. **Part 2:** Evaluations and results
3. **Part 3:** Business and cost
4. **Part 4:** Benefits of CoreWeave Forge"""),

        # 7
        *part("Part 1: The agent and the fine-tuned model", "Weave traces the agent; W&B Models tracks the fine-tune"),
        # 9
        h2("Training architecture: a LoRA fine-tune on CoreWeave Serverless SFT"),
        chart("fig_training"),
        note("scripts/train_sft_serverless.py (ART 0.5.24, ServerlessBackend), selfhosted/serve_qwen38.sh, "
             "scripts/run_eval.py. The LoRA's settings are in its Artifact (adapter_config.json)."),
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
        callout("Why it matters: off the shelf, gpt-oss-120b reads 「2024年度」 as the calendar year and gets 43% of 年度 "
                "questions right; with these six lines, 100%, and 72.6% → 94.9% overall (Part 2: the biggest lever). "
                "What the glossary can't guarantee, the guardrail checks (two sections on)."),
        note("In the prompt the six rules are written in Japanese (src/ja_sql/agent.py, GLOSSARY). Accuracy: the factory "
             "test, gpt-oss-120b's first run without and with the glossary."),
        # 10
        h2("Confidence = agreement of 3 samples"),
        p("Each question is answered 3 times, independently (temperature 0.7). The answer goes out only when all 3 "
          "samples return the same rows; otherwise the question is escalated to an analyst."),
        chart("fig_agreement"),
        md("""**Why agreement:** the model can't say when it's wrong, so answering or escalating needs a signal measured on every answer:

- **It separates right from wrong:** on the factory test (3 runs), answers all 3 samples agreed on were right 99.3% of the time for the fine-tuned 27B and 100% for gpt-oss-120b; when the samples disagreed, 71.9% and 44.4%
- **It works for any model:** it compares the rows the queries return, not the SQL text or the model's internals, so two different queries that return the same rows agree
- **It's cheap:** the 3 samples run in parallel; with gpt-oss-120b a question costs $0.00075, all 3 samples included
- **Its blind spot:** all 3 samples can agree on the same mistake (a misread 年度, or the wrong column), hence the guardrail (next section). On databases never seen in training, agreed answers are right only 80.0% of the time for the fine-tuned 27B (gpt-oss-120b: 76.5%), so a new database starts with an analyst checking the answers

**Escalate = hand to an analyst:** the assistant doesn't answer. It replies 「担当者に確認します」 ("I'll check with the person in charge") with the reason (the samples disagree, or the period check failed), and the question goes to an analyst, who answers it the way it's done today: about 30 minutes, ¥3,000 of their time.

**The threshold:** the most automation with wrong answers at most 1%. Every measure is a share of all questions:

- **Safe automation:** answered automatically and correct
- **Wrong-answer rate:** answered automatically but wrong
- **Escalation rate:** handed to an analyst
- **Cost per question:** the AI cost of the 3 samples
- **Monthly saving:** today − (escalated + wrong + AI)

**How it's measured:** 117 factory questions in 7 categories, 3 runs per configuration, 5 scorers (execution accuracy, grounded numbers, efficiency, guardrail, LLM judge). Same questions, tools, step limit, concurrency and scorer for every model; API errors counted separately; differences checked with McNemar's test. The LLM judge's likely-wrong tag: precision 0.88, recall 0.93 against execution accuracy (mean of 3 runs)."""),
        # 11
        h2("年度 guardrail: agreeing on the wrong period escalates"),
        p("The failure confidence can't stop: when all 3 samples read 「2025年度」 (fiscal 2025: April 2025 to March "
          "2026) as January to December, they agree on the same wrong range. The guardrail compares the SQL's dates "
          "with the period the question names, and escalates when they don't match."),
        chart("fig_guardrail"),
        md("""- **Three verdicts:** *ok* (the dates match: no change), *mismatch* (clearly different: escalate), *unverifiable* (no readable dates: counted)
- **A Weave guardrail:** the draft runs as an op and call.apply_scorer scores it, so the verdict is on every trace; it's a rule, so it costs nothing per call
- **Checked on the gold SQL:** 0 false alarms on all 390 gold queries; calendar misreads, strftime('%Y') and wrong quarters all come out as mismatches"""),
        # 12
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
                "longer matches the rows. All 10,962 BIRD questions translated in ~25 min on the H200; 97.1% pass every "
                "check. Published as ronantakizawa/BIRD-SQL-Japanese on Hugging Face (CC BY-SA 4.0)."),
        note("Bake-off scores from results/translate/bakeoff.json (W&B run translation-bakeoff, WMT26 en→ja method). "
             "Counts from results/mix_v3_stats.json and data/sft_measure_v31.jsonl."),
        # 15
        h2("In W&B: the training run"),
        chart("fig_training_run"),
        training_charts(),
        note(f"The charts are the run's own logged data ({F.TRAINING_RUN}), drawn live by W&B: the training job on "
             "CoreWeave logged one row per step; smoothed curves show the raw values faint. GPU utilization comes from the "
             "run's system metrics. Tiles: report_figures.training_run() over the 3,984 steps; loss = mean of the first "
             "10 and the last 100 steps. The job started its first step 1 h 30 min after it was submitted (the queue and "
             "the start-up)."),
        p(["Live in W&B: ", wr.Link("the training run", TRAINING_URL), " and ",
           wr.Link("its workspace view (every logged metric, GPU system metrics)", VIEWS["training"]), "."]),

        # 16
        *part("Part 2: Evaluations and results", "The fine-tuned 27B against gpt-oss-120b, on the same questions"),
        # 17
        h2("Benchmark: which configuration to deploy"),
        chart("fig_benchmark"),
        callout("Deploy now: gpt-oss-120b + glossary + guardrail: 89.7% answered automatically and correctly (88.9%–90.6% "
                "over 3 runs), 0 wrong, 10.3% to an analyst; $0.00075 a question, ¥2.69M a month saved (at W&B Inference "
                "prices). The untrained 27B can't automate anything at the 1% limit. The fine-tuned 27B is as accurate as "
                "gpt-oss-120b (94.3%) but automates less, 81.2%: its samples disagree more often (two sections on)."),
        note("Share of all questions, mean of runs, guardrail on. 117 questions × 3 runs (gpt-oss without glossary: 1 run). "
             "Thresholds are chosen on the same questions, so automation is slightly optimistic."),
        # 18
        h2("A fine-tuned 27B matches gpt-oss-120b at a quarter of the size"),
        chart("fig_factory_runs"),
        md("""- **A tie:** 94.3% each. Over the 3 runs, each was right on 20 questions the other got wrong: McNemar p = 1.0
- **On databases it never saw:** the fine-tuned 27B is ahead on Spider dev and BIRD dev (+5.9 and +2.8 points, p = 0.0002 and 0.046) and level on manufacturing (+3.4, p = 0.15)
- **A quarter of the size, not of the cost:** 27B vs 117B parameters, but a dense 27B computes with all 27B for every token, where gpt-oss-120b uses 5.1B: 11× the price per question at W&B Inference rates (Part 3)
- **What fine-tuning added:** the same 27B untrained scores 88.3% and can't automate at the 1% limit; fine-tuned, 94.3% and 81.2%. Thinking on doesn't help the untrained 27B: 82.9% in one run, so the LoRA is trained and served without it"""),
        note("Paired McNemar test on the same questions, runs pooled (src/ja_sql/stats.py). Unseen databases: lenient "
             "scoring, one run each."),
        # 19
        h2("Unseen real databases: the fine-tuned 27B beats gpt-oss-120b on two of three"),
        chart("fig_unseen"),
        md("""- **The fine-tuned 27B vs gpt-oss-120b (paired, lenient):** manufacturing +3.4 points (p = 0.15): a tie · Spider dev +5.9 points (p = 0.0002): the 27B ahead · BIRD dev +2.8 points (p = 0.046): the 27B ahead, narrowly
- **What fine-tuning added:** against the same 27B untrained, +11.1, +17.3 and +6.8 points (p < 0.0001 on each)
- **BIRD dev's 43 flagged translations,** scored on their own (the questions the translation checks flag, left out of BIRD dev above): every model scores lower than on the clean questions. Fine-tuned 27B 25.6%, gpt-oss-120b 34.9%, untrained 27B 39.5%; fine-tuned vs gpt-oss p = 0.45, too few questions to tell them apart
- **Why lenient scoring:** strict scoring counts extra columns as wrong. The fine-tuned 27B learned the benchmarks' answer format; gpt-oss and the untrained 27B didn't. Strict, on manufacturing, gpt-oss scores 32.0% and the fine-tuned 27B 52.9%; lenient (the gold rows appear in the answer), 50.4% and 53.8%. Lenient is the fair comparison, so the results above use it"""),
        callout("Fine-tuned on Spider and BIRD in Japanese, the 27B gains on every database it never saw, and beats "
                "gpt-oss-120b, 4× its size, on two of three."),
        note("One run per model per database (t0). Paired test = McNemar on the same questions (src/ja_sql/stats.py). "
             "Lenient = the answer's columns, in some order, reproduce the gold rows exactly (scripts/rescore_lenient.py). "
             "BIRD is machine-translated."),
        # 20
        h2("Safe automation: gpt-oss-120b automates more in every run"),
        chart("fig_safe_runs"),
        md("""- **Why the fine-tuned 27B automates less:** its 3 samples disagree on 64 of 351 answers (gpt-oss-120b: 36), and a disagreement goes to an analyst. The 27B's split answers are still right 71.9% of the time, so the vote sends right answers away too
- **The targeted examples work:** 42 training examples where the measure named decides the table (不良数 defects, not 停止分 downtime). On 27 new phrasings the fine-tuned 27B scores 100% in all 3 runs
- **Next:** read the 64 split answers in Weave, the questions the 27B finds ambiguous, and add training examples for them"""),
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
             "年度, and the guardrail is what makes it safe (0.0% → 53.0%). With the glossary, gpt-oss and the "
             "fine-tuned 27B read the periods right, so the guardrail had nothing to block: it stays on as the safety "
             "net."),

        # 23
        *part("Part 3: Business and cost"),
        # 26
        h2("AI cost: per token on W&B Inference"),
        chart("fig_cost"),
        md("""- **gpt-oss-120b + harness:** $0.00075 a question, $0.75 a month for this customer's 1,000 questions: **the cheapest**
- **The fine-tuned 27B:** $0.0081 a question, 11× gpt-oss-120b: a LoRA is billed at its base model's price, and a dense 27B reads all 27B parameters for every token, where gpt-oss-120b reads 5.1B
- **Either way the AI is a rounding error:** under $10 a month, against ¥3,000,000 of analyst time (next section)"""),
        note("W&B Inference list prices (prices.json, from the Forge pricing page): gpt-oss-120b $0.03 / $0.17 per 1M "
             "input / output tokens, Qwen3.8-27B $0.40 / $3.00. Tokens measured on the factory test: 3 samples a "
             "question, mean of 3 runs."),
        # 27
        h2("Cost analysis: all the money is analyst time"),
        callout("Monthly saving = today − (escalated work + wrong answers + AI cost). Today: 1,000 × 30 min × ¥6,000/h = "
                "¥3,000,000 a month."),
        chart("fig_cards"),
        md("""- **So:** a wrong answer costs 17× an escalation: when unsure, escalate, and invest in what raises safe automation (the glossary, the guardrail, fine-tuning)
- **GPU spend:** about 17 H200-hours at an external GPU vendor, ~$92 at $5.40 an hour, for the whole project: translating BIRD, serving the models for the evaluations, earlier experiments, idle time. The training job ran on Serverless SFT: 1 h 43 min, about $4.60 at list price
- **Assumptions:** all invented; measure the customer's volume and time first"""),

        # 28
        *part("Part 4: Benefits of CoreWeave Forge"),
        # 29
        h2("This project runs the CoreWeave Forge AI loop end to end"),
        chart("fig_loop"),
        callout("Forge's pitch is one connected loop instead of separate tools with a handoff at each step. Here the handoffs "
                "were scripts I wrote: copying results back from the VM, re-scoring and rebuilding the Report. Every step "
                "still landed in one Forge project, so each number links back to its data, run and traces."),
        note("Loop stages as CoreWeave describes them: coreweave.com/products/coreweave-forge and the Forge launch blog "
             "(Sept 30, 2026)."),
        # 30
        h2("How this project captured the benefits of CoreWeave Forge"),
        md("""- **One system of record:** every dataset, run, evaluation and trace connected, so you can see what changed and whether it helped. *Here:* sft-mix-v3.1 → the Serverless SFT run → its LoRA → the evaluation runs that loaded it → the Report; make report rebuilds every number from the logged results, byte for byte.
- **Confidence on your own workload:** evaluate before shipping and keep checking while it runs. *Here:* the factory test, a probe of new phrasings and 3 unseen databases; paired tests decide; 8 Automations watch for regressions and prompt ARIA.
- **Production behavior feeds the next version:** flagged traces become training data and release-gate evaluations. *Here:* a repeated mistake seen in the evaluation rows (summing downtime for defects) became 42 targeted training examples and a probe of 27 new phrasings that checks it.
- **Open to any model, framework and cloud:** connect workloads wherever they run, keep assets portable. *Here:* training on Forge's Serverless SFT, serving by vLLM on an H200 at an external GPU vendor, all tracked in Forge; the LoRA is a plain PEFT file that vLLM loads by its W&B name.
- **Guardrails and agents on the same data:** scorers that block outputs; agents that read your runs. *Here:* the 年度 check runs as a Weave scorer on each draft (0 false alarms on 390 gold queries); Claude Code answered questions over the W&B MCP server."""),
        note("Benefits paraphrased from coreweave.com/products/coreweave-forge, the launch blog and press release (Sept 30, "
             "2026). My first W&B project, built and benchmarked for this demo (not run in production)."),
        # 31
        h2("What Forge took off my hands, and what it would with credits"),
        md("""- **Serverless SFT (used here):** fine-tuning with nothing to provision: register the model, submit the data, get a W&B run and a LoRA Artifact. *Here:* the job waited 1 h 30 min for its first step (jobs start in the order submitted), then trained 1 h 43 min on one GPU: about $4.60 at the list price of $2.70 per active GPU-hour.
- **Model Distillation (private preview):** Forge's version of what I built by hand: train a small open model on your task, score it head-to-head against the model you run today on your own traffic, move traffic in slices, keep the old model as a reference. *Here:* the fine-tuned 27B vs gpt-oss-120b, paired tests on the same questions, by script.
- **Serverless Inference:** open models from a catalogue, pay per token, traces and evaluations attached, and a trained LoRA served by its name. *Here:* vLLM on our H200 loaded the LoRA under that same name; at per-token prices 1,000 questions a month cost under $10.
- **Agent Lens and ARIA:** Agent Lens scores live traffic and clusters failures (CoreWeave claims 20% better failure detection). ARIA, now GA, analyzes runs and proposes the next experiment. *Here:* failure analysis by script and over MCP; the Automations already send prompts to ARIA."""),
        note("Prices and features from coreweave.com (Forge product pages, Model Distillation page, Forge launch blog), "
             "checked Dec 9, 2026. Not tested here: the account had no inference credits (W&B Inference returned 402)."),

        # 32
        *part("Final Remarks", "Next steps"),
        # 34
        h2("What we'd do next"),
        md("""- **More evaluation:** 0 wrong on 117 only bounds the rate at ~3%; showing 1% needs ~380 with no errors; start with 50–100 questions the customer's staff write
- **Choose thresholds on other questions:** choose on run 1, report on runs 2 and 3
- **Start on the customer's questions:** draft-for-analyst mode on a new database until an evaluation on their own questions meets the limit
- **A cheaper student:** the same data on a 3B-active model (Qwen3.6-35B-A3B, also on Serverless SFT), to bring the cost per question near gpt-oss-120b's
- **Fewer split answers:** training examples for the questions where the 27B's samples disagree (Weave shows them)
- **Production:** gpt-oss-120b on Serverless Inference with the harness on every answer (the fine-tuned LoRA once it automates as much), Agent Lens scoring live traffic, corrected escalations back into training data
- **Scale:** Serverless SFT for the next students; on a customer's own GPUs, the same training multi-node on SUNK"""),
        # 35
        *part("Thank you!"),
        p("Ronan Takizawa"),
        p("W&B Demo Project"),
    ]


def save(new_blocks: list) -> str:
    """Update the project's report in place (same report ID), or create it."""
    import wandb
    import wandb_workspaces.reports.v2 as wr
    existing = [r for r in wandb.Api(timeout=60).reports(f"{ENTITY}/{PROJECT}")
                if r.display_name in (TITLE, *OLD_TITLES)]
    if existing:
        report = wr.Report.from_url(max(existing, key=lambda r: r.updated_at).url)
        report.title, report.description, report.width, report.blocks = TITLE, DESCRIPTION, WIDTH, new_blocks
    else:
        report = wr.Report(project=PROJECT, entity=ENTITY, title=TITLE, description=DESCRIPTION, width=WIDTH,
                           blocks=new_blocks)
    report.save()
    return report.url


def main() -> None:
    import report_figures as F
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="check the numbers and build the blocks; no W&B calls")
    ap.add_argument("--dump", type=Path, help="write every figure's shapes to this JSON file (for a local preview)")
    ap.add_argument("--figures-run", metavar="RUN_ID", help="update this report-figures run instead of starting one")
    args = ap.parse_args()
    have_results = (RESULTS / f"{S31}_t0.jsonl").exists()
    if have_results:
        check()
    elif not args.dry_run:
        raise SystemExit("no results/ to check the report's numbers against (make results)")
    else:
        print("check skipped: no results/ (make results)")
    if args.dry_run:
        print(f"dry run: {len(blocks('dry-run', 'entity/preset'))} blocks built; nothing saved")
        if args.dump and have_results:
            F.dump(F.draw_all(F.numbers()), args.dump)
            print("wrote", args.dump)
        return
    require_entity()
    import wandb
    api = wandb.Api(timeout=120)
    (RESULTS / "training_run.json").write_text(json.dumps(F.training_run(api, ENTITY, PROJECT), indent=1))
    data = ROOT / "artifacts" / f"{F.TRAINING_DATA}:v0"  # the training rows the report shows come from this copy
    if not (data / "sft_mix_v31.jsonl").exists():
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
    fig_run = log_figures(figs, rows, resume=args.figures_run)
    wait_for_tables(fig_run, sorted(figs) + [ROW_TABLE.format(r["source"]) for r in rows])
    print("report:", save(blocks(fig_run, preset)))


if __name__ == "__main__":
    main()
