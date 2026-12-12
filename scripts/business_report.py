"""Side-by-side business comparison of evaluated configurations (the table for the decision slide).

For each results file: accuracy, safe automation rate, wrong-answer rate and escalation rate at the
threshold that meets the customer's wrong-answer limit, cost per question, and monthly saving.
Optionally logs the table to W&B (--log), so it can go straight into the Report.

Inputs are run_eval.py's per-question records (results/<config>_t<trial>.jsonl). Each keeps the question's confidence
(the share of its 3 samples that agree: 0, 1/3, 2/3 or 1), its final SQL, the 年度 guardrail verdict and the cost.
At a threshold t the agent answers when confidence reaches t, the run finished with SQL and the guardrail doesn't
block; otherwise an analyst takes the question (ja_sql.business). For each file the chosen t gives the most safe
automation (answered and correct) whose wrong-answer rate stays within max_wrong_rate (1% in
business_assumptions.json). When no t does, every question goes to an analyst and the threshold prints as "-".
Monthly saving = the analyst cost of answering every question by hand - (analyst time on the escalations + the cost
of the wrong answers + the AI cost). pipeline_coreweave.sh runs it on the factory runs of the fine-tuned model and
gpt-oss-120b.

Usage:
  python scripts/business_report.py results/deepseek-v4.1-flash-glossary-n3_t0.jsonl \
      results/qwen3.6-35b-a3b-glossary-n3_t0.jsonl results/trained-n3_t0.jsonl
  python scripts/business_report.py results/*_t0.jsonl --max-wrong 0.02     # sensitivity
"""
import argparse
from pathlib import Path

from _common import ENTITY, PROJECT, ROOT, read_jsonl
from ja_sql.business import load_assumptions, summarize


def main() -> None:
    """One row of business measures per results file: printed, and logged as a W&B table with --log."""
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--max-wrong", type=float, help="override the customer's wrong-answer limit")
    ap.add_argument("--volume", type=int, help="override questions per month")
    ap.add_argument("--log", action="store_true", help="log the table to W&B")
    args = ap.parse_args()
    a = load_assumptions(ROOT / "business_assumptions.json")  # every business number's assumptions, in one file
    # sensitivity: the same evaluations under another limit or volume, with no extra model calls
    if args.max_wrong is not None:
        a["max_wrong_rate"] = args.max_wrong
    if args.volume is not None:
        a["questions_per_month"] = args.volume

    cols = ["config", "accuracy", "automation", "wrong", "escalated", "threshold", "usd_per_question",
            "ai_cost_yen", "monthly_saving_yen", "analyst_hours_saved"]
    rows = []
    for f in args.files:
        recs = read_jsonl(Path(f))
        b = summarize(recs, a)  # the threshold search, with the 年度 guardrail on (mode "mismatch")
        c, v = b["chosen"], b["value"]  # the chosen operating point, and its monthly value in yen
        # accuracy counts every question; automation, wrong and escalated are shares of all questions, summing to 1
        rows.append([Path(f).stem, sum(r["correct"] for r in recs) / len(recs), c["automation_rate"],
                     c["wrong_rate"], c["escalation_rate"], c["threshold"], b["usd_per_question"],
                     v["ai_cost_yen"], v["monthly_saving_yen"], v["analyst_hours_saved"]])
    print(f"Assumptions: {a['questions_per_month']} questions/month, {a['analyst_minutes_per_question']} min each, "
          f"¥{a['analyst_yen_per_hour']}/h, wrong answer ¥{a['cost_per_wrong_answer_yen']}, "
          f"max wrong rate {a['max_wrong_rate']:.1%}")
    print(" | ".join(cols))
    for r in rows:  # None prints as "-": no threshold within the limit, or no price for the model
        print(" | ".join("-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x)) for x in r))
    if args.log:
        import wandb
        sens = args.max_wrong is not None or args.volume is not None  # a sensitivity run gets its own name
        # the assumptions go into the run config, so the table is never read without them
        run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="business-report",
                         name=f"business-report{'-sensitivity' if sens else ''}", config=a)
        run.log({"business_comparison": wandb.Table(columns=cols, data=rows)})
        run.finish()


if __name__ == "__main__":
    main()
