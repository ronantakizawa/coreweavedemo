"""Side-by-side business comparison of evaluated configurations (the table for the decision slide).

For each results file: accuracy, safe automation rate, wrong-answer rate and escalation rate at the
threshold that meets the customer's wrong-answer limit, cost per question, and monthly saving.
Optionally logs the table to W&B (--log), so it can go straight into the Report.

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
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--max-wrong", type=float, help="override the customer's wrong-answer limit")
    ap.add_argument("--volume", type=int, help="override questions per month")
    ap.add_argument("--log", action="store_true", help="log the table to W&B")
    args = ap.parse_args()
    a = load_assumptions(ROOT / "business_assumptions.json")
    if args.max_wrong is not None:
        a["max_wrong_rate"] = args.max_wrong
    if args.volume is not None:
        a["questions_per_month"] = args.volume

    cols = ["config", "accuracy", "automation", "wrong", "escalated", "threshold", "usd_per_question",
            "ai_cost_yen", "monthly_saving_yen", "analyst_hours_saved"]
    rows = []
    for f in args.files:
        recs = read_jsonl(Path(f))
        b = summarize(recs, a)
        c, v = b["chosen"], b["value"]
        rows.append([Path(f).stem, sum(r["correct"] for r in recs) / len(recs), c["automation_rate"],
                     c["wrong_rate"], c["escalation_rate"], c["threshold"], b["usd_per_question"],
                     v["ai_cost_yen"], v["monthly_saving_yen"], v["analyst_hours_saved"]])
    print(f"Assumptions: {a['questions_per_month']} questions/month, {a['analyst_minutes_per_question']} min each, "
          f"¥{a['analyst_yen_per_hour']}/h, wrong answer ¥{a['cost_per_wrong_answer_yen']}, "
          f"max wrong rate {a['max_wrong_rate']:.1%}")
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join("-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x)) for x in r))
    if args.log:
        import wandb
        sens = args.max_wrong is not None or args.volume is not None
        run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="business-report",
                         name=f"business-report{'-sensitivity' if sens else ''}", config=a)
        run.log({"business_comparison": wandb.Table(columns=cols, data=rows)})
        run.finish()


if __name__ == "__main__":
    main()
