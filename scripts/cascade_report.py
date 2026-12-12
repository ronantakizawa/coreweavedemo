"""Cascade: how much traffic needs the large model?

Replays student -> large model -> analyst from two evaluations that run_eval.py already logged (same
questions, same settings), so it costs nothing extra. Compares, as business measures:

  student-only            the cheap model answers or escalates to an analyst
  large-only              the large model answers or escalates
  cascade                 student first; if it isn't confident, ask the large model; then an analyst
  ... each with and without the 年度 guardrail

For every configuration: safe automation, wrong-answer rate, escalation, cost per question, monthly
saving, and (for cascades) large_model_share, the share of questions the large model answered. A question it ran on
and then escalated counts as the analyst's, so this share understates the traffic (and cost) that reaches the large
model: every question the student declines.

How the replay works (ja_sql.business.cascade_records): a question goes to the student first. If the student would
escalate it at its threshold, the large model's logged answer to the same question is used, unless the large model
would escalate it too; then an analyst takes it. A question's cost adds up every tier that ran on it. Each tier keeps
the threshold chosen on its own standalone run (PITFALLS.md 38h), and the cascade is measured as it ran, with no
second threshold search. The replay assumes each tier behaves on the questions it receives as in its full run (38i).
pipeline_coreweave.sh runs it once per factory run (--out results/cascade_ft_t<run>.json, run cascade-ft-t<run>).

Usage:
  python scripts/cascade_report.py --student results/trained-glossary-n3_t0.jsonl \
      --large results/deepseek-v4.1-flash-glossary-n3_t0.jsonl --log
"""
import argparse
import json
from pathlib import Path

from _common import ENTITY, PROJECT, RESULTS, ROOT, read_jsonl
from ja_sql.business import cascade_records, decided_measures, load_assumptions, monthly_value, summarize


def row(name: str, recs: list[dict], a: dict, guard: str, decided: bool = False) -> dict:
    """One configuration's business measures, as a table row.

    A single model gets the threshold search (summarize: the most safe automation within the wrong-answer limit). A
    cascade has already decided every question, so it is measured as it ran (decided=True).
    """
    b = summarize(recs, a, guard=guard)  # for a cascade, only its cost per question is used (every tier included)
    c, v = b["chosen"], b["value"]
    if decided:  # a cascade: report what it did instead of searching thresholds again
        c = decided_measures(recs, a["max_wrong_rate"])
        v = monthly_value(c, b["usd_per_question"], a)
    tiers = [r.get("tier") for r in recs if r.get("tier")]  # cascade records name the tier that took each question
    return {"config": name, "guard": guard, "automation": c["automation_rate"], "wrong": c["wrong_rate"],
            "escalated": c["escalation_rate"], "meets_target": c["meets_target"],
            "usd_per_question": b["usd_per_question"], "monthly_saving_yen": v["monthly_saving_yen"],
            "large_model_share": (sum(t == "large" for t in tiers) / len(recs)) if tiers else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="run_eval.py results for the cheap model")
    ap.add_argument("--large", required=True, help="run_eval.py results for the large model")
    ap.add_argument("--threshold", type=float, help="confidence each tier needs to answer (default: each tier's "
                    "own threshold, chosen on its standalone run to meet the wrong-answer limit)")
    ap.add_argument("--out", type=Path, default=RESULTS / "cascade_report.json",
                    help="results file (build_report.py reads cascade_report.json and cascade_v2_t*.json)")
    ap.add_argument("--name", default="cascade-report", help="W&B run name with --log")
    ap.add_argument("--log", action="store_true")
    args = ap.parse_args()
    a = load_assumptions(ROOT / "business_assumptions.json")
    s, l = read_jsonl(Path(args.student)), read_jsonl(Path(args.large))
    # the replay pairs the two runs question by question
    assert {r["id"] for r in s} == {r["id"] for r in l}, "the two runs must cover the same questions"

    rows = []
    for guard in ("off", "mismatch"):  # without and with the 年度 guardrail: what the guardrail adds
        rows.append(row("student-only", s, a, guard))
        rows.append(row("large-only", l, a, guard))
        # each tier's threshold: --threshold for both, or the one its standalone run chose under the same guard mode
        ths = [args.threshold if args.threshold is not None else summarize(x, a, guard=guard)["chosen"]["threshold"]
               for x in (s, l)]
        ths = [1.0 if t is None else t for t in ths]  # a tier that never meets the limit answers only when unanimous
        casc = cascade_records([("student", s, ths[0]), ("large", l, ths[1])], guard=guard)
        rows.append(row("cascade", casc, a, "off", decided=True))  # guard already applied inside each tier
        rows[-1]["tier_thresholds"] = ths
        rows[-1]["guard"] = guard  # label the cascade with the guard mode its tiers used
    for r in rows:
        r.setdefault("tier_thresholds", None)
    cols = [k for k in rows[0] if k != "tier_thresholds"]  # the thresholds list stays in the JSON only
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join("-" if r[k] is None else (f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]))
                         for k in cols))
    out = args.out
    out.write_text(json.dumps({"student": args.student, "large": args.large, "rows": rows}, ensure_ascii=False,
                              indent=1))
    if args.log:
        import wandb
        # the configuration within the wrong-answer limit that saves the most per month
        best = max((r for r in rows if r["meets_target"]), key=lambda r: r["monthly_saving_yen"], default=None)
        run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="cascade", name=args.name,
                         config={"student": Path(args.student).stem, "large": Path(args.large).stem,
                                 "threshold": args.threshold or "per-tier"} | a)
        summary = {"cascade_table": wandb.Table(columns=cols, data=[[r[k] for k in cols] for r in rows])}
        for r in rows:  # flat metrics so report bar charts can read them
            key = f"{r['config']}/{r['guard']}"
            summary |= {f"{key}/{m}": r[m] for m in ("automation", "wrong", "escalated", "usd_per_question",
                                                       "monthly_saving_yen", "large_model_share")
                        if r[m] is not None}
        if best:
            summary["best_config"] = f"{best['config']} (guard {best['guard']})"
        run.log(summary)
        run.finish()


if __name__ == "__main__":
    main()
