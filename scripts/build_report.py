"""Build the W&B Report: a benchmark experiments report, business first.

Follows the W&B Reports format (docs: products/wandb/reports):
  - Organize runs:      each section has its own run set (evaluations, cascade, training), filtered by
                        run name, so new runs land in the right place.
  - Embed visualizations: panels read live run metrics and tables, so they update as runs are logged.
  - Describe findings:  commentary under each panel grid, filled with the numbers from results/.
  - Share:             the report's "..." menu > Download > PDF or LaTeX. This script also writes
                        results/report.md, the same text with the numbers, as an offline fallback.

Run it last, after the evaluations and cascade_report.py. Re-running creates a new
report; edit the saved one in the UI for wording changes.

Usage:
  python scripts/build_report.py               # save to W&B and write results/report.md
  python scripts/build_report.py --dry-run     # validate blocks and write results/report.md only
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from _common import ENTITY, PROJECT, RESULTS, ROOT, read_jsonl, require_entity
from ja_sql.business import guard_effect, load_assumptions, summarize

TITLE = "Japanese analytics assistant: benchmark experiments report"
FORGE = "https://forge.coreweave.com"


# ---------- evidence from results/ ----------

def eval_files() -> list[Path]:
    return sorted(p for p in RESULTS.glob("*_t*.jsonl") if re.search(r"_t\d+\.jsonl$", p.name))


def evidence(a: dict) -> dict:
    ev = {"configs": [], "cascade": None, "traffic": None, "mined": None}
    for p in eval_files():
        recs = read_jsonl(p)
        g, o = summarize(recs, a, guard="mismatch"), summarize(recs, a, guard="off")
        t = g["chosen"]["threshold"]  # None when no threshold meets the limit; 0.0 is a valid choice
        ge = guard_effect(recs, threshold=1.0 if t is None else t)
        ev["configs"].append({"name": p.stem, "n": len(recs), "accuracy": sum(r["correct"] for r in recs) / len(recs),
                              "chosen": g["chosen"], "value": g["value"], "usd": g["usd_per_question"],
                              "noguard": o["chosen"], "guard": ge})
    if (RESULTS / "cascade_report.json").exists():
        ev["cascade"] = json.loads((RESULTS / "cascade_report.json").read_text())
    if (RESULTS / "traffic_log.jsonl").exists():
        log = read_jsonl(RESULTS / "traffic_log.jsonl")
        ev["traffic"] = {"turns": len(log), "escalated": sum(bool(r.get("escalated")) for r in log),
                         "reasons": dict(Counter(r.get("escalation_reason") or "answered" for r in log)),
                         "tiers": dict(Counter(r.get("tier", "single") for r in log))}
    if (RESULTS / "traffic_failures.jsonl").exists():
        f = read_jsonl(RESULTS / "traffic_failures.jsonl")
        ev["mined"] = {"failures": len(f), "by_type": dict(Counter(x["failure_type"] for x in f))}
    return ev


def pct(x) -> str:
    return "-" if x is None else f"{x:.1%}"


def yen(x) -> str:
    if x is None:
        return "-"
    return f"¥{x:,.0f}" if x >= 0 else f"−¥{-x:,.0f}"


def usd(x) -> str:
    return "-" if x is None else f"${x:.4f}"


def best_config(ev: dict) -> dict | None:
    ok = [c for c in ev["configs"] if c["chosen"]["meets_target"]]
    return max(ok, key=lambda c: c["value"]["monthly_saving_yen"]) if ok else None


# ---------- findings text (shared by the W&B report and the markdown fallback) ----------

def findings(ev: dict, a: dict) -> dict[str, str]:
    t = {}
    b = best_config(ev)
    casc = [r for r in (ev["cascade"] or {}).get("rows", []) if r["config"] == "cascade" and r["guard"] == "mismatch"
            and r["meets_target"]]
    if casc and (not b or casc[0]["monthly_saving_yen"] > b["value"]["monthly_saving_yen"]):
        r = casc[0]
        t["bottom"] = (f"Recommendation: deploy the cascade (cheap student first, large model for what it declines, "
                       f"then an analyst) with the 年度 guardrail. It answers {pct(r['automation'])} of questions "
                       f"automatically and correctly, sends {pct(r['escalated'])} to an analyst and lets "
                       f"{pct(r['wrong'])} through wrong (limit {pct(a['max_wrong_rate'])}). Only "
                       f"{pct(r['large_model_share'])} of questions need the large model. Estimated saving "
                       f"{yen(r['monthly_saving_yen'])} a month after AI cost, on the assumptions below.")
    elif b:
        t["bottom"] = (f"Recommendation: deploy {b['name']} with the 年度 guardrail. It answers "
                       f"{pct(b['chosen']['automation_rate'])} of questions automatically and correctly, sends "
                       f"{pct(b['chosen']['escalation_rate'])} to an analyst, and lets {pct(b['chosen']['wrong_rate'])} "
                       f"through wrong (limit {pct(a['max_wrong_rate'])}). Estimated saving "
                       f"{yen(b['value']['monthly_saving_yen'])} a month after AI cost, on the assumptions below.")
    elif ev["configs"]:
        t["bottom"] = (f"No configuration met the {pct(a['max_wrong_rate'])} wrong-answer limit yet. The table below "
                       "shows how close each one came; the next step is in 'What we'd do next'.")
    else:
        t["bottom"] = "No evaluations found in results/. Run scripts/run_eval.py first."
    if ev["configs"]:
        rows = ["| Configuration | Accuracy | Safe automation | Wrong | Escalated | $/question | Monthly saving |",
                "|---|---|---|---|---|---|---|"]
        for c in ev["configs"]:
            ch = c["chosen"]
            rows.append(f"| {c['name']} | {pct(c['accuracy'])} | {pct(ch['automation_rate'])} | {pct(ch['wrong_rate'])} "
                        f"| {pct(ch['escalation_rate'])} | {usd(c['usd'])} "
                        f"| {yen(c['value']['monthly_saving_yen'])} |")
        t["bench_table"] = "\n".join(rows)
        n = ev["configs"][0]["n"]
        t["bench"] = (f"Each configuration answered the same {n} held-out factory questions 3 times; agreement of the "
                      "3 answers is the confidence. The threshold is picked per configuration as the most automation "
                      f"that keeps wrong answers under {pct(a['max_wrong_rate'])}. Accuracy alone would pick a different "
                      "winner: what the customer buys is safe automation at a bounded error rate.")
        tot = Counter()
        for c in ev["configs"]:
            tot.update({k: v for k, v in c["guard"].items() if isinstance(v, int)})
        t["guard"] = (f"Across all configurations the guardrail blocked {tot['blocked']} confident answers: "
                      f"{tot['prevented']} were wrong (prevented), {tot['false_alarms']} were right (false alarms), and "
                      f"{tot['missed']} confident wrong answers had another cause and got through. These are answers "
                      "where all 3 samples agreed, so the confidence check alone would have sent them out.")
    else:
        t["bench"] = t["guard"] = "Not run yet: scripts/run_eval.py."
        t["bench_table"] = ""
    if ev["cascade"]:
        rows = ["| Configuration | Guard | Safe automation | Wrong | Escalated | $/question | Monthly saving | Large-model share |",
                "|---|---|---|---|---|---|---|---|"]
        for r in ev["cascade"]["rows"]:
            rows.append(f"| {r['config']} | {r['guard']} | {pct(r['automation'])} | {pct(r['wrong'])} | {pct(r['escalated'])} "
                        f"| {usd(r['usd_per_question'])} | {yen(r['monthly_saving_yen'])} | {pct(r['large_model_share'])} |")
        t["cascade_table"] = "\n".join(rows)
        t["cascade"] = ("The cascade asks the cheap student first and sends only the questions it declines to the large "
                        "model, then to an analyst. It is replayed from the two evaluations above, so it costs nothing "
                        "extra to measure. The question it answers: how much traffic needs the large model?")
    else:
        t["cascade"], t["cascade_table"] = "Not run yet: scripts/cascade_report.py.", ""
    t["training"] = ("Serverless SFT trains a LoRA adapter on the student base model from a versioned dataset Artifact; "
                     "every checkpoint is hosted on Serverless Inference. val/reward is accuracy on held-out logistics "
                     "questions (a different schema from the factory test set), step 0 is the untrained base model.")
    if ev["mined"]:
        t["mined"] = (f"{ev['mined']['failures']} simulated production turns failed or escalated "
                      f"({ev['mined']['by_type']}); their corrected SQL was added to the training data for run S3 "
                      "(lineage below).")
    else:
        t["mined"] = "Failure mining not run yet: scripts/simulate_traffic.py, then scripts/mine_failures.py."
    if ev["traffic"]:
        tr = ev["traffic"]
        t["prod"] = (f"{tr['turns']} simulated turns: {tr['escalated']} escalated (reasons {tr['reasons']}; tiers "
                     f"{tr['tiers']}). The 2 deliberately unanswerable questions must be escalated or tagged; if they "
                     "aren't, the monitor isn't working.")
    else:
        t["prod"] = "Not run yet: scripts/simulate_traffic.py."
    return t


ASSUMPTIONS_MD = """| Assumption | Value |
|---|---|
| Questions per month | {questions_per_month:,} |
| Analyst time per question today | {analyst_minutes_per_question} min |
| Analyst cost | ¥{analyst_yen_per_hour:,}/hour |
| Cost of one wrong number reaching a manager | ¥{cost_per_wrong_answer_yen:,} |
| Maximum wrong-answer rate the customer accepts | {max_wrong_rate:.0%} |
| Exchange rate | ¥{yen_per_usd}/$ |

All values are invented for a demo customer (a Japanese manufacturer with 5 plants, synthetic data)."""

NEXT = ["RL with an execution reward (SQL result matches), starting from the SFT student, if the cascade still "
        "sends too much traffic to the large model.",
        "More evaluation questions: with ~117 questions, 0 wrong answers only proves the wrong-answer rate is below "
        "about 3% (95% Wilson bound). Showing it is below 1% needs about 380 questions with no errors.",
        "Replace the invented business assumptions with the customer's numbers and re-run business_report.py.",
        "In production, retrain on corrected escalations on a schedule (this repo's loop, or CoreWeave Model "
        "Distillation, currently in private preview)."]

CAVEATS = ["Synthetic data and an invented customer; no real company data.",
           "One variable changes per run; trials are repeated and paired tests (compare.py) back any 'better' claim.",
           "Cost uses per-token prices from PRICES_JSON; a model without a price makes its cost and saving blank "
           "instead of silently low.",
           "The cascade is replayed from logged evaluations; live cascade traffic is in the production section."]


# ---------- the W&B report ----------

def build_blocks(ev: dict, a: dict, t: dict):
    import wandb_workspaces.reports.v2 as wr

    E, P = ENTITY, PROJECT

    def grid(name: str, query: str, panels: list):
        return wr.PanelGrid(runsets=[wr.Runset(E, P, name, query=query)], panels=panels)

    biz = ["biz/automation_rate", "biz/wrong_rate", "biz/escalation_rate"]
    casc = [f"{c}/mismatch/{m}" for m in ("automation", "wrong") for c in ("student-only", "large-only", "cascade")]
    return [
        wr.P("This report was created from metrics logged to W&B over the course of evaluation, training and "
             "simulated production. Scroll to explore the benchmark runs, panels and commentary. Panels are live: "
             "they update when new runs are logged. To share it offline, use the report's ... menu, Download, "
             "then PDF or LaTeX."),
        wr.TableOfContents(),
        wr.H1("Bottom line"),
        wr.CalloutBlock(t["bottom"]),
        wr.H1("1. The business question"),
        wr.P("Plant managers ask for numbers such as 「2025年度上期の名古屋工場の不良数」 and wait days for an analyst. "
             "Can an assistant answer most of them in seconds without letting wrong numbers through, and what is "
             "the cheapest way to run it? Japanese business calendars are the hard part: 年度 runs April to March, "
             "上期 is April to September, and 令和 years need converting."),
        wr.MarkdownBlock(ASSUMPTIONS_MD.format(**a)),
        wr.H1("2. Benchmark runs: which configuration to deploy"),
        grid("Evaluations", "eval-", [
            wr.BarPlot(title="Safe automation / wrong / escalated (at the chosen threshold)", metrics=biz),
            wr.BarPlot(title="Monthly saving after AI cost (¥)", metrics=["biz/monthly_saving_yen"]),
            wr.ScatterPlot(title="Cost per question vs safe automation", x="biz/usd_per_question",
                           y="biz/automation_rate"),
            wr.BarPlot(title="Execution accuracy", metrics=["accuracy"]),
            wr.WeavePanelSummaryTable(table_name="policy_curve"),
            wr.RunComparer(diff_only="split"),
        ]),
        wr.P(t["bench"]),
        wr.MarkdownBlock(t["bench_table"] or "_No evaluation results yet._"),
        wr.H1("3. The 年度 guardrail: catching confidently wrong answers"),
        wr.P("Three samples agreeing doesn't help when all three share the same misreading of 年度. A rule checks "
             "that the SQL's date range matches the period in the question (年度, 上期/下期, 四半期, 令和, 暦年) and "
             "escalates when it doesn't. It runs as a Weave guardrail scorer on every answer, costs nothing per call, "
             "and raised no false alarms on the 390 gold queries in the dataset."),
        grid("Evaluations", "eval-", [
            wr.BarPlot(title="Wrong-answer rate: confidence only vs with guardrail",
                       metrics=["biz_noguard/wrong_rate", "biz/wrong_rate"]),
            wr.BarPlot(title="What the guardrail did", metrics=["guard/prevented", "guard/false_alarms", "guard/missed"]),
            wr.BarPlot(title="Safe automation: confidence only vs with guardrail",
                       metrics=["biz_noguard/automation_rate", "biz/automation_rate"]),
        ]),
        wr.P(t["guard"]),
        wr.H1("4. Cascade: how much traffic needs the large model?"),
        grid("Cascade", "cascade-report", [
            wr.BarPlot(title="Safe automation and wrong answers (guard on)", metrics=casc),
            wr.BarPlot(title="Cost per question ($, guard on)",
                       metrics=[f"{c}/mismatch/usd_per_question" for c in ("student-only", "large-only", "cascade")]),
            wr.WeavePanelSummaryTable(table_name="cascade_table"),
        ]),
        wr.P(t["cascade"]),
        wr.MarkdownBlock(t["cascade_table"] or "_No cascade results yet._"),
        wr.H1("5. Training the cheap student with Serverless SFT"),
        grid("Training", "ja-sql-", [
            wr.LinePlot(title="Training loss", x="training_step", y=["loss/train"]),
            wr.LinePlot(title="Validation accuracy (held-out logistics questions)", x="training_step", y=["val/reward"]),
        ]),
        wr.P(t["training"]),
        wr.P(t["mined"]),
        wr.WeaveBlockArtifact(E, P, "sft-gold-plus-mined", tab="lineage"),
        wr.H1("6. Production monitoring"),
        wr.P(t["prod"]),
        wr.UnorderedList([
            "Weave Signals / Agent Lens AI tags: likely-wrong (an LLM judge with the same definition as the offline "
            "judge, whose precision and recall are in the evaluation runs) and escalated.",
            "Agent Lens Insights clusters failed turns into categories such as Missed requirement and Incorrect "
            "result; a 年度 cluster there means the guardrail or the training data needs another rule.",
            "Turn attributes ja_sql.escalation_reason, ja_sql.guard_verdict and ja_sql.tier make every escalation "
            "filterable.",
        ]),
        wr.P(["Open the traces: ", wr.Link("Agent Lens", f"{FORGE}/agent-lens"), " (conversations and Insights) and ",
              wr.Link("this W&B project", f"{FORGE}/wandb/{E}/{P}"), " (Weave Traces, Evaluations, Signals)."]),
        wr.H1("What we'd do next"),
        wr.UnorderedList(NEXT),
        wr.H1("Method notes and caveats"),
        wr.UnorderedList(CAVEATS),
    ]


def markdown(ev: dict, a: dict, t: dict) -> str:
    md = [f"# {TITLE}", "", "Offline copy of the W&B Report text with the numbers from results/. The live report "
          "adds the panels; export it from the report's ... menu (Download > PDF or LaTeX).", "",
          "## Bottom line", "", f"> {t['bottom']}", "", "## 1. The business question", "", ASSUMPTIONS_MD.format(**a), "",
          "## 2. Benchmark runs", "", t["bench"], "", t["bench_table"], "",
          "## 3. The 年度 guardrail", "", t["guard"], "", "## 4. Cascade", "", t["cascade"], "", t["cascade_table"], "",
          "## 5. Training the cheap student", "", t["training"], "", t["mined"], "",
          "## 6. Production monitoring", "", t["prod"], "", "## What we'd do next", ""] + [f"- {x}" for x in NEXT] + \
         ["", "## Method notes and caveats", ""] + [f"- {x}" for x in CAVEATS]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="validate blocks and write results/report.md only")
    args = ap.parse_args()
    a = load_assumptions(ROOT / "business_assumptions.json")
    ev = evidence(a)
    t = findings(ev, a)
    (RESULTS / "report.md").write_text(markdown(ev, a, t), encoding="utf-8")
    print("wrote", RESULTS / "report.md")
    if args.dry_run:
        blocks = build_blocks(ev, a, t)  # constructing the blocks validates their fields
        print(f"dry run: {len(blocks)} blocks validated; not saved")
        return
    require_entity()
    import wandb_workspaces.reports.v2 as wr
    report = wr.Report(project=PROJECT, entity=ENTITY, title=TITLE, width="fluid",
                       description="Can a Japanese analytics assistant answer most questions safely, and what's "
                                   "the cheapest way to run it? Weave evaluations, Serverless SFT, a 年度 guardrail "
                                   "and a student-to-large-model cascade.",
                       blocks=build_blocks(ev, a, t))
    report.save()
    print("report:", report.url)


if __name__ == "__main__":
    main()
