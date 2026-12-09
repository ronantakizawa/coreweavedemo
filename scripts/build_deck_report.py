"""The W&B Report: the presentation deck as a report, slides 1 to 35 (cover to "Thank you!"), in the deck's order.

One section per slide, under the slide's title. Text and tables are written out. Charts and diagrams are the deck's own
figures: each slide cropped to its content (no title, no footnote) and logged as an image to the W&B run deck-figures.
Where the deck shows W&B itself (the artifact lineage, the training runs, the serving benchmark) the report has the live
W&B panels instead of the screenshot.

The deck's numbers are fixed in its text and figures, so check() first recomputes the headline ones from the logged
results (results/, results/lenient/, results/serving_*.json) and refuses to publish if any differ. The full analysis,
with every number rebuilt from the results, is results/report.md (build_report.py, make report).

Usage:
  python scripts/build_deck_report.py --dry-run                   # check the numbers, build the blocks; no W&B calls
  python scripts/build_deck_report.py --figures path/to/deck.pdf  # crop and log the figures (needs pdftoppm), publish
  python scripts/build_deck_report.py                             # publish with the latest deck-figures run
Publishing updates the project's report in place (same report ID).
"""
import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from _common import ENTITY, PROJECT, RESULTS, ROOT, read_jsonl, require_entity

sys.path.insert(0, str(ROOT / "src"))
TITLE = "A Japanese analytics assistant that answers safely and runs cheaply"
OLD_TITLES = ("Japanese analytics assistant: benchmark experiments report",)
DESCRIPTION = "W&B Demo Project · Ronan Takizawa"
WIDTH = "fixed"
S31, BIG, BASE = "vllm-qwen3-4b-sft-v3-1-glossary-n3", "vllm-gpt-oss-120b-glossary-n3", "vllm-qwen3-4b-glossary-n3"
# Crop boxes in PDF points (the deck's pages are 960 x 540 pt): each slide's content without its title and footnote.
FIGURES = {8: (30, 84, 928, 492), 9: (30, 84, 928, 491), 12: (30, 100, 928, 452), 17: (30, 92, 928, 424),
           18: (30, 92, 928, 410), 19: (30, 90, 928, 440), 20: (30, 92, 928, 424), 21: (30, 92, 930, 424),
           22: (30, 92, 930, 420), 24: (30, 92, 930, 488), 26: (30, 92, 930, 420), 27: (30, 96, 930, 420),
           29: (30, 92, 930, 486)}
# Panel height for a full-width figure: report panel grids use 32 px rows with 16 px gaps; the figure fills an assumed
# ~1,100 px wide panel, plus ~100 px for the panel's title bar and step slider.
PANEL_PX, CHROME_PX, ROW_PX = 1100, 100, 48


def check() -> None:
    """The deck's headline numbers, recomputed from the logged results; exits if any differ from the deck."""
    import json

    from ja_sql.business import load_assumptions, summarize
    from ja_sql.stats import mcnemar_exact

    def rows(name: str) -> list[dict]:
        return read_jsonl(RESULTS / f"{name}.jsonl")

    def acc(recs: list[dict]) -> float:
        return 100 * sum(r["correct"] for r in recs) / len(recs)

    a = load_assumptions(ROOT / "business_assumptions.json")
    safe = lambda name: 100 * summarize(rows(name), a, guard="mismatch")["chosen"]["automation_rate"]  # noqa: E731
    pct = 0.05  # the deck shows one decimal
    checks = [("factory accuracy, v3.1 runs", [97.4, 96.6, 97.4], [acc(rows(f"{S31}_t{t}")) for t in range(3)], pct),
              ("factory accuracy, gpt-oss runs", [94.9, 93.2, 94.9], [acc(rows(f"{BIG}_t{t}")) for t in range(3)], pct),
              ("safe automation, v3.1 runs", [0.0, 94.0, 92.3], [safe(f"{S31}_t{t}") for t in range(3)], pct),
              ("safe automation, gpt-oss runs", [89.7, 90.6, 88.9], [safe(f"{BIG}_t{t}") for t in range(3)], pct)]
    for split, want in (("manufacturing_ja", [26.2, 49.6, 50.4]), ("spider_dev_ja", [17.4, 71.0, 68.8]),
                        ("bird_dev_ja", [22.7, 45.7, 51.4])):
        checks.append((f"lenient {split}: base 4B, v3.1, gpt-oss", want,
                       [acc(read_jsonl(RESULTS / "lenient" / f"{m}-{split}_t0.jsonl")) for m in (BASE, S31, BIG)], pct))
    big, small = [], []
    for t in range(3):
        b = {r["id"]: r["correct"] for r in rows(f"{BIG}_t{t}")}
        s = {r["id"]: r["correct"] for r in rows(f"{S31}_t{t}")}
        big += [b[i] for i in sorted(b)]
        small += [s[i] for i in sorted(b)]
    m = mcnemar_exact(big, small)
    checks.append(("factory, runs pooled: only v3.1 right, only gpt-oss right", [20, 10], [m["only_b"], m["only_a"]], 0))
    serving = [json.loads((RESULTS / f"serving_{p}.json").read_text())["summary"]
               for p in ("vllm-gpt-oss-120b", "vllm-qwen3-4b-sft")]
    for key, want, tol in (("capacity_total_tokens_per_s", [13752, 84416], 0.5), ("capacity_e2e_p95_s", [6.4, 1.9], 0.05),
                           ("selfhosted_usd_per_m_tokens_at_capacity", [0.109, 0.018], 0.0005),
                           ("serverless_usd_per_m_tokens_same_mix", [0.054, 0.148], 0.0005)):
        checks.append((f"serving {key}: gpt-oss, 4B", want, [s[key] for s in serving], tol))
    bad = [(label, want, [round(g, 3) for g in got]) for label, want, got, tol in checks
           if any(abs(g - w) > tol + 1e-9 for g, w in zip(got, want))]
    if bad:
        raise SystemExit("the deck's numbers differ from the results:\n" + "\n".join(f"  {b}" for b in bad))
    print(f"check: the deck's numbers match the logged results ({len(checks)} groups)")


def render_figures(pdf: Path, out: Path, dpi: int = 200) -> list[Path]:
    s = dpi / 72
    for n, (x0, y0, x1, y1) in FIGURES.items():
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", str(dpi), "-f", str(n), "-l", str(n),
                        "-x", str(round(x0 * s)), "-y", str(round(y0 * s)), "-W", str(round((x1 - x0) * s)),
                        "-H", str(round((y1 - y0) * s)), str(pdf), str(out / f"fig_{n:02d}")], check=True)
    return sorted(out.glob("fig_*.png"))


def log_figures(files: list[Path]) -> str:
    import wandb
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="report-media", name="deck-figures",
                     config={"source": "the presentation deck (PDF)", "crop_boxes_pt": FIGURES})
    run.log({f.stem: wandb.Image(str(f)) for f in files})
    run.finish()
    return run.id


def figures_run() -> str:
    import wandb
    runs = wandb.Api(timeout=60).runs(f"{ENTITY}/{PROJECT}", filters={"display_name": "deck-figures"},
                                      order="-created_at")
    ids = [r.id for r in runs if r.state == "finished"]
    if not ids:
        raise SystemExit("no deck-figures run yet: run with --figures path/to/deck.pdf")
    return ids[0]


def blocks(fig_run: str) -> list:
    import wandb_workspaces.reports.v2 as wr
    E, P = ENTITY, PROJECT
    h1, h2, p, callout = wr.H1, wr.H2, wr.P, wr.CalloutBlock

    def md(text: str):  # escape $ and ~ so they print as written (no inline math, no strikethrough)
        return wr.MarkdownBlock(text.replace("$", "\\$").replace("~", "\\~"))

    def note(text: str):  # the slide's footnote
        return md(f"*{text}*")

    def grid(name: str, query: str, panels: list, groupby: list[str] | None = None, filters: str = "",
             hide: bool = False):
        return wr.PanelGrid(runsets=[wr.Runset(E, P, name, query=query, groupby=groupby or [], filters=filters)],
                            panels=panels, hide_run_sets=hide)

    def figure(n: int):
        x0, y0, x1, y1 = FIGURES[n]
        h = math.ceil((PANEL_PX * (y1 - y0) / (x1 - x0) + CHROME_PX + 16) / ROW_PX)
        return grid("Deck figures", "", [wr.MediaBrowser(title=f"Slide {n}", media_keys=[f"fig_{n:02d}"], num_columns=1,
                                                         layout=wr.Layout(x=0, y=0, w=24, h=h))],
                    filters=f"Metric('ID') == '{fig_run}'", hide=True)

    def part(title: str, subtitle: str = "") -> list:  # the deck's dark section slides
        return [wr.HorizontalRule(), h1(title)] + ([p(subtitle)] if subtitle else [])

    return [
        # 1 · cover
        md("""> 「2025年度上期の仙台工場の不良数の合計は？」

**fine-tuned Qwen3-4B (v3.1) + glossary** (3 of 3 samples agree)

```sql
SELECT SUM("不良数")
FROM "生産実績" AS "T1"
JOIN "工場" AS "T2" ON "T1"."工場ID" = "T2"."工場ID"
WHERE "T2"."工場名" = '仙台工場'
  AND "T1"."生産日" BETWEEN '2025-04-01' AND '2025-09-30'
```

**年度 guardrail: ok (Apr–Sep)**

| 工場名 | 不良数 |
|---|---|
| 仙台工場 | 842 |"""),
        # 2
        h2("Agenda"),
        md("""1. **Project overview:** the business problem, why this project, what changed from the plan
2. **Part 1: The agent and the fine-tuned model:** inference and training architecture, the harness, the v3.1 training run
3. **Part 2: Evaluations and results:** the fine-tuned 4B vs gpt-oss-120b, unseen databases, what the harness adds
4. **Part 3: Business, cost and technical benefits:** throughput and cost per GPU, own GPU or per token, where the money is
5. **Part 4: Benefits of CoreWeave Forge:** the Forge AI loop in this project, and what Forge would take off my hands
6. **Final remarks:** product feedback and next steps"""),

        *part("Project overview"),
        # 3
        h2("A Japanese analytics assistant, built with W&B"),
        md("""- **Build:** a tool-calling agent that answers Japanese questions by running SQL on SQLite; synthetic factory DB (evaluation only) and logistics DB (training only)
- **Evaluate:** Weave evaluations of 117 held-out questions, 3 runs each, scored by executing the SQL; measured as safe automation and monthly saving
- **Guard:** escalate when the 3 samples disagree, or when they agree on the wrong 年度 period (the 年度 guardrail)
- **Train:** LoRA on Qwen3-4B on one H200; MFU and GPU metrics in W&B Models, data and adapters as Artifacts
- **Result:** the fine-tuned 4B (v3.1, 1/30 of the size) answers 97.2% of the factory questions right, against 94.3% for gpt-oss-120b, and serves 6× more tokens per GPU
- **Harness:** glossary, a 3-sample vote and the 年度 guardrail take gpt-oss-120b from 0.0% to 89.7% answered automatically and correctly, with 0 wrong
- **Real data:** the fine-tuned 4B (v3.1), trained on Spider and BIRD in Japanese, ties gpt-oss-120b on unseen manufacturing databases (49.6% vs 50.4%)"""),
        # 4
        h2("Why this project: trust, time and cost"),
        md("""- **Today:** plant managers ask analysts and wait days: 1,000 questions × 30 min × ¥6,000/h = ¥3,000,000 a month
- **Risk:** a wrong number in a management report: assumed ¥50,000 each; at most 1% of questions
- **Why generic models fail:** 年度 = April to March, 上期/下期 halves, quarters, 令和 years, Japanese table names
- **Execution gives the answer key:** text-to-SQL can be scored exactly by running the query, so the evaluation is trustworthy

**Same question, misread period, wrong number**

| Reading | Period | Defects |
|---|---|---|
| **Right (上期 = Apr–Sep)** | **2025-04 → 09** | **842** |
| Calendar misread (Jan–Jun) | 2025-01 → 06 | 907 |

The gap is 65 (8%). Both queries run without error and look plausible."""),
        callout("Off the shelf, gpt-oss-120b gets 43% of 年度 and 64% of 四半期 questions right."),
        # 5
        h2("What changed from the plan, and why"),
        md("""| | Plan | What we ran (why) |
|---|---|---|
| **Inference** | W&B Inference (serverless) | **vLLM on one H200** (no credits: 402) |
| **Training** | Serverless SFT | **LoRA on an H200** (GPU metrics and MFU) |
| **Large model** | DeepSeek-V4.1-Flash | **gpt-oss-120b** (fits one H200) |
| **Fine-tuned model** | Qwen3.6-35B-A3B | **Qwen3-4B + LoRA** (shares the GPU) |
| **Training data** | sft-gold (synthetic) | **15,933 examples:** real public data + targeted (v3.1) |
| **Safety** | 3-sample confidence | **+ 6-line glossary + 年度 guardrail** |
| **Closed model** | in the comparison | **skipped** (no API credits) |"""),
        # 6
        h2("The four parts"),
        md("""1. **Part 1:** The agent and the fine-tuned model
2. **Part 2:** Evaluations and results
3. **Part 3:** Business, cost and technical benefits
4. **Part 4:** Benefits of CoreWeave Forge"""),

        # 7
        *part("Part 1: The agent and the fine-tuned model", "Weave traces the agent; W&B Models tracks the fine-tune"),
        # 8
        h2("Inference architecture: the agent, its harness and vLLM"),
        figure(8),
        note("scripts/demo_up.sh (vLLM flags), scripts/demo.sh (tunnel), src/ja_sql/agent.py, src/ja_sql/sqlcheck.py, "
             "src/ja_sql/calendar_guard.py. gpt-oss-120b sizes from OpenAI's model card."),
        # 9
        h2("Training architecture: a LoRA fine-tune on one H200"),
        figure(9),
        note("scripts/pipeline_v31.sh, scripts/train_sft_local.py, scripts/watch_vm.sh, scripts/export_gpu_telemetry.py, "
             "requirements-local-gpu.txt."),
        # 10
        h2("Confidence = agreement of 3 samples"),
        md("""**Answer only when all 3 samples agree**

| Samples | Results | Decision |
|---|---|---|
| all 3 agree | 842 · 842 · 842 | **answer** |
| they disagree | 842 · 907 · 842 | **「担当者に確認します」** |

Threshold: the most automation with wrong answers at most 1%.

| Measure (share of all questions) | Meaning |
|---|---|
| Safe automation | answered automatically and correct |
| Wrong-answer rate | answered automatically but wrong |
| Escalation rate | handed to an analyst |
| Cost per question | AI cost of the 3 samples |
| Monthly saving | today − (escalated + wrong + AI) |

- **Evaluation:** 117 factory questions in 7 categories, 3 runs per configuration, 5 scorers (execution accuracy, grounded numbers, efficiency, guardrail, LLM judge)
- **Fair comparison:** same questions, tools, step limit, concurrency and scorer; API errors counted separately; differences checked with McNemar's test
- **LLM judge (likely-wrong tag):** precision 0.88, recall 0.93 against execution accuracy (mean of 3 runs)"""),
        # 11
        h2("年度 guardrail: agreeing on the wrong period escalates"),
        md("""**The failure confidence can't stop:** read 「2025年度」 as Jan–Dec and all 3 samples agree on the same wrong range.

```sql
WHERE f."生産日" BETWEEN '2025-01-01' AND '2025-12-31'
```

**confidence 1.0 (3/3 agree) → would go out.** Guardrail: expected 2025-04-01 to 2026-03-31 → mismatch → escalate.

| Question says | Expected range |
|---|---|
| 2025年度 | 2025-04-01 → 2026-03-31 |
| 2025年度上期 / 下期 | 04-01 → 09-30 / 10-01 → 03-31 |
| 2025年度第4四半期 | 2026-01-01 → 2026-03-31 |
| 令和7年6月 | 2025-06-01 → 2025-06-30 |
| 2025年 (no 年度) | 2025-01-01 → 2025-12-31 |

- **Three verdicts:** ok: matches → no change; mismatch: clearly different → escalate; unverifiable: no readable dates → counted
- **A Weave guardrail:** the draft runs as an op; call.apply_scorer scores it; the verdict is on every trace; a rule: zero cost per call
- **Checked on the gold SQL:** 0 false alarms on all 390 gold queries; calendar misreads, strftime('%Y') and wrong quarters all mismatch"""),
        # 12
        h2("What the v3.1 training run records"),
        figure(12),
        note("Settings from scripts/pipeline_v31.sh (train_sft_local.py arguments). Mix counts from "
             "results/mix_v3_stats.json."),
        # 13
        h2("In W&B: the lineage of the v3.1 training data"),
        wr.WeaveBlockArtifact(E, P, "sft-mix-v3.1", tab="lineage"),
        note("W&B Artifacts lineage (live): text2sql-sources, bird-ja and sft-gold-v2 → sft-mix-v3; plus the 42 targeted "
             "examples (sft-measure-v31) → sft-mix-v3.1, the v3.1 run's input. factory-eval feeds that step only for an "
             "overlap check on the new probe questions; the targeted examples use the logistics database, never the "
             "factory test database."),
        # 14
        h2("How v3.1's training data was built"),
        md("""1. **Sources:** Spider in MultiSpider's human Japanese; BIRD in English; our fiscal-calendar examples
2. **Translate BIRD:** bake-off on Spider dev against human Japanese; value preservation decides
3. **Build the mix:** 15,723 tool-calling conversations, every gold query executed; two manufacturing databases held out for testing; Artifact sft-mix-v3
4. **Add targeted examples:** 42 logistics questions where the measure named (不良数 defects, not 停止分 downtime) decides the table, every phrasing for every measure; × 5 → sft-mix-v3.1
5. **Train and test:** LoRA rank 8, 1 epoch on one H200, then databases never seen in training. The whole job: ~1 GPU-hour, ~$6

| Translator (WMT26 en→ja) | COMET | chrF | Values kept |
|---|---|---|---|
| **Qingqiu-MT-9B (chosen)** | **0.898** | **36.6** | **94.7%** |
| gpt-oss-120b | 0.904 | 39.8 | 87.7% |
| Lumen | 0.901 | 36.1 | 33.0% |"""),
        callout("Why value preservation decides: quality was close (COMET and chrF are translation-quality scores). Lumen "
                "translated database values ('France' → フランス), which breaks the gold SQL: the translated question no "
                "longer matches the rows. All 10,962 BIRD questions translated in ~25 min on the H200; 97.1% pass every "
                "check. Published as ronantakizawa/BIRD-SQL-Japanese on Hugging Face (CC BY-SA 4.0)."),
        note("Bake-off scores from SUMMARY.md §7 (W&B run translation-bakeoff). Counts from results/mix_v3_stats.json and "
             "data/sft_measure_v31.jsonl; job time and cost from SUMMARY.md §3."),
        # 15
        h2("In W&B: the training runs compared"),
        grid("Training", "local-", [
            wr.LinePlot(title="Training loss", x="train/global_step", y=["train/loss"]),
            wr.BarPlot(title="Best validation loss (held-out logistics questions)", metrics=["eval/best_loss"]),
            wr.BarPlot(title="Training throughput (tokens/s per GPU)", metrics=["perf/tokens_per_s_per_gpu"]),
            wr.BarPlot(title="MFU (median)", metrics=["perf/mfu_median"]),
        ], groupby=["config.data", "config.lora_r", "config.no_grad_ckpt"],
            filters="Tags() not in ['sandbox-superseded', 'smoke'] and State == 'finished'"),
        note("W&B panels (live): loss, best validation loss, tokens/s and MFU per run. sft-mix-v3.1 is the v3.1 run; the "
             "others are earlier runs, kept for the comparison: lower validation loss did not mean higher accuracy."),

        # 16
        *part("Part 2: Evaluations and results", "The fine-tuned 4B against gpt-oss-120b, on the same questions"),
        # 17
        h2("Benchmark: which configuration to deploy"),
        figure(17),
        note("117 questions × 3 runs (gpt-oss without glossary: 1 run). Thresholds are chosen on the same questions, so "
             "automation is slightly optimistic."),
        # 18
        h2("A fine-tuned 4B matches gpt-oss-120b at 1/30 of the size"),
        figure(18),
        note("Paired McNemar test on the same questions, runs pooled (src/ja_sql/stats.py). Unseen databases: lenient "
             "scoring, one run each."),
        # 19
        h2("Unseen real databases: the 4B ties gpt-oss-120b on two of three"),
        figure(19),
        note("One run per model per database (t0). Paired test = McNemar on the same questions (src/ja_sql/stats.py). "
             "Lenient = the answer's columns, in some order, reproduce the gold rows exactly (scripts/rescore_lenient.py). "
             "BIRD is machine-translated."),
        # 20
        h2("Safe automation: the fine-tuned 4B wins 2 runs of 3 and fails 1"),
        figure(20),
        note("117 factory questions × 3 runs; the threshold is chosen per run on the same questions. Probe: "
             "data/factory_probe.jsonl."),
        # 21
        h2("The glossary is the biggest lever"),
        figure(21),
        note("Glossary: 6 lines in the system prompt (年度, halves, quarters, 令和, calendar year, rates)."),
        # 22
        h2("What the guardrail did"),
        figure(22),
        note("Totals over these configurations' factory runs that meet the 1% limit. Without the glossary gpt-oss misreads "
             "年度, and the guardrail is what makes it safe (0.0% → 53.0%). With the glossary, gpt-oss and v3.1 read the "
             "periods right, so the guardrail had nothing to block: it stays on as the safety net."),

        # 23
        *part("Part 3: Business, cost and technical benefits"),
        # 24
        h2("Technical benefits: the 4B serves 6× more per GPU"),
        figure(24),
        note("scripts/bench_serving.py on one H200, each model alone, agent-shaped requests, highest load with p95 ≤ 8 s "
             "per call (the 4B's is a lower bound: it was still within 8 s at the top load tested). Measured with an "
             "earlier adapter of the same 4B; GPU $5.40/h."),
        # 25
        h2("In W&B: the serving benchmark"),
        grid("Serving", "serving-bench-", [
            wr.BarPlot(title="Throughput at capacity (tokens/s)", metrics=["capacity_total_tokens_per_s"]),
            wr.WeavePanelSummaryTable(table_name="levels"),
        ]),
        note("W&B panels (live): throughput at capacity per model, one benchmark run each, with every load level in "
             "runs.summary[\"levels\"]."),
        # 26
        h2("Serving cost: own GPU or per token"),
        figure(26),
        note("vLLM 0.34, agent-shaped requests, best throughput with p95 ≤ 8 s per call. GPU $5.40/hour (Nebius H200 "
             "on-demand). The 4B's per-token price uses Qwen3.6-35B-A3B's rate as a stand-in."),
        # 27
        h2("Cost analysis: all the money is analyst time"),
        figure(27),

        # 28
        *part("Part 4: Benefits of CoreWeave Forge"),
        # 29
        h2("This project runs the CoreWeave Forge AI loop end to end"),
        figure(29),
        note("Loop stages as CoreWeave describes them: coreweave.com/products/coreweave-forge and the Forge launch blog "
             "(Sept 30, 2026)."),
        # 30
        h2("How this project captured the benefits of CoreWeave Forge"),
        md("""| Forge benefit (CoreWeave's claim) | What it means | Evidence from this project |
|---|---|---|
| **One system of record** | every dataset, run, evaluation and trace connected, so you can see what changed and whether it helped | sft-mix-v3.1 → the v3.1 run → its adapter → 50 evaluations → the Report; make report rebuilds every number from the logged results, byte for byte |
| **Confidence on your own workload** | evaluate before shipping and keep checking while it runs | the factory test, a probe of new phrasings and 3 unseen databases; paired tests decide; 8 Automations watch for regressions and prompt ARIA |
| **Production behavior feeds the next version** | flagged traces become training data and release-gate evaluations | the 4B's one repeated mistake, seen in the evaluation rows, became 42 targeted examples and the probe that checks the fix |
| **Open to any model, framework and cloud** | connect workloads wherever they run, keep assets portable | open models served by vLLM on a Nebius H200, Transformers + PEFT training, all tracked in Forge; adapters are plain LoRA files |
| **Guardrails and agents on the same data** | scorers that block outputs; agents that read your runs | the 年度 check runs as a Weave scorer on each draft (0 false alarms on 390 gold queries); Claude Code answered questions over the W&B MCP server |"""),
        note("Benefits paraphrased from coreweave.com/products/coreweave-forge, the launch blog and press release (Sept 30, "
             "2026). My first W&B project, built and benchmarked for this demo (not run in production)."),
        # 31
        h2("What Forge would take off my hands, with credits"),
        md("""- **Model Distillation (private preview):** Forge's version of what I built by hand: train a small open model on your task, score it head-to-head against the model you run today on your own traffic, move traffic in slices, keep the old model as a reference. *Here:* the fine-tuned 4B vs gpt-oss-120b, paired tests on the same questions, by script.
- **Serverless SFT:** fine-tuning with nothing to provision, $2.70 per GPU-hour (only active training time is billed). *Here:* a rented H200 at $5.40/h, a watcher script to stop it, and one night of 3 idle GPU hours. Needs a supported base model.
- **Serverless Inference:** open models from a catalogue, pay per token, traces and evaluations attached. *Here:* two vLLM servers to start before every demo; at per-token prices 1,000 questions a month cost under $1.
- **Agent Lens and ARIA:** Agent Lens scores live traffic and clusters failures (CoreWeave claims 20% better failure detection). ARIA, now GA, analyzes runs and proposes the next experiment. *Here:* failure analysis by script and over MCP; the Automations already send prompts to ARIA."""),
        note("Prices and features from coreweave.com (Forge product pages, Model Distillation page, Forge launch blog), "
             "checked Dec 9, 2026. Not tested here: the account had no inference credits (W&B Inference returned 402)."),

        # 32
        *part("Final Remarks", "Product feedback and next steps"),
        # 33
        h2("Product feedback"),
        md("""- **No inference credits on a new account:** W&B Inference returned 402, which also blocked Serverless SFT; a small trial credit would get a new user to a first evaluation
- **Weave links point at wandb.ai:** on a Forge account weave.init and call.ui_url link to wandb.ai; WANDB_APP_URL works around it
- **Agents summary shows 0 tokens:** usage is recorded on chat spans only and isn't rolled up to the agent
- **MCP evaluation summary is empty:** summarize_evaluation_tool doesn't see EvaluationLogger scores
- **Worked well:** EvaluationLogger with nested traces, MCP's diagnose_run_tool, Automations with ARIA prompts"""),
        # 34
        h2("What we'd do next"),
        md("""- **More evaluation:** 0 wrong on 117 only bounds the rate at ~3%; showing 1% needs ~380 with no errors; start with 50–100 questions the customer's staff write
- **Choose thresholds on other questions:** choose on run 1, report on runs 2 and 3
- **Start on the customer's questions:** draft-for-analyst mode on a new database until an evaluation on their own questions meets the limit
- **Fine-tune v3.2:** a measure check in the harness, a few more targeted examples, checkpoints chosen on the probe
- **Scaling point (optional):** Qwen3-30B-A3B on the same mix (3B active, serves at about the 4B's cost; ~3–4 h, ~$20)
- **Production:** the fine-tuned 4B on Dedicated Inference (or gpt-oss-120b on Serverless Inference) with the harness on every answer, Agent Lens scoring live traffic, corrected escalations back into training data
- **Scale:** on a customer's GPUs the same training runs multi-node on SUNK; per token, Serverless SFT"""),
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="check the numbers and build the blocks; no W&B calls")
    ap.add_argument("--figures", type=Path, metavar="DECK_PDF", help="crop the deck's figures and log them first")
    args = ap.parse_args()
    if (RESULTS / f"{S31}_t0.jsonl").exists():
        check()
    elif args.dry_run:
        print("check skipped: no results/ (make results)")
    else:
        raise SystemExit("no results/ to check the deck's numbers against (make results)")
    if args.dry_run:
        print(f"dry run: {len(blocks('dry-run'))} blocks built; nothing saved")
        return
    require_entity()
    if args.figures:
        with tempfile.TemporaryDirectory() as tmp:
            fig_run = log_figures(render_figures(args.figures, Path(tmp)))
    else:
        fig_run = figures_run()
    print("report:", save(blocks(fig_run)))


if __name__ == "__main__":
    main()
