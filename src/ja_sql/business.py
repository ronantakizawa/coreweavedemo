"""Turn per-question evaluation records into business measures.

Per question we know: was the SQL correct, how confident was the agent (agreement of n samples),
and what it cost. For any confidence threshold t the agent:
  - answers automatically when confidence >= t and it has SQL,
  - otherwise escalates to an analyst.
That gives, as shares of all questions:
  safe automation rate   answered automatically AND correct
  wrong-answer rate      answered automatically AND wrong   (reaches a manager unchecked)
  escalation rate        sent to an analyst
The customer picks the maximum wrong-answer rate they accept; we pick the threshold with the most
automation that stays under it, then price the result with the assumptions in business_assumptions.json.

The 年度 guardrail (calendar_guard.py) is applied on top: a confident answer whose date range doesn't
match the question is escalated too. Records keep the guard verdict, so every guard mode is scored
offline from the same evaluation (guard="off" reproduces the confidence-only policy).

A record is one question's row in results/*.jsonl, written by run_eval.py: correct, confidence, sql, finished,
guard_verdict, cost_usd. Everything here is arithmetic on those rows, with no model calls. run_eval.py logs
summarize() and guard_effect() with each evaluation; the W&B Report (build_deck_report.py, report_figures.py) and
the console's business page replay the policy from the same files.
"""
import json
from pathlib import Path

from .calendar_guard import guard_blocks

def load_assumptions(path: Path) -> dict:
    """business_assumptions.json: question volume, analyst minutes and pay, the cost of a wrong answer, the
    wrong-answer limit and the exchange rate. Invented for the demo customer; the customer's numbers replace them."""
    return json.loads(path.read_text(encoding="utf-8"))


def answers(r: dict, t: float, guard: str = "mismatch") -> bool:
    """Would the agent answer this question automatically at threshold t with this guard mode?

    The same rule as agent.decide. Thresholds come from rounded confidences (0.6667): the 1e-3 tolerance keeps a 2/3
    vote at the 2/3 threshold. Older records have no finished field (taken as finished) or guard verdict (n/a).
    """
    return bool(r.get("sql")) and r.get("confidence", 0.0) >= t - 1e-3 and r.get("finished", True) and \
        not guard_blocks(r.get("guard_verdict", "n/a"), guard)


def policy_curve(records: list[dict], thresholds=None, guard: str = "mismatch") -> list[dict]:
    """One point per distinct confidence value seen (with n=3 samples: 1/3, 2/3, 1), plus 0."""
    n = len(records)
    if thresholds is None:
        thresholds = sorted({0.0} | {round(r.get("confidence", 0.0), 4) for r in records})
    out = []
    for t in thresholds:
        answered = [r for r in records if answers(r, t, guard)]
        right = sum(r["correct"] for r in answered)
        # Every rate is a share of all n questions, so automation + wrong + escalation = 1. The precision is the
        # share of automatic answers that are right.
        out.append({"threshold": t,
                    "automation_rate": right / n,
                    "wrong_rate": (len(answered) - right) / n,
                    "escalation_rate": (n - len(answered)) / n,
                    "precision_of_auto_answers": right / len(answered) if answered else 0.0})
    return out


def choose(curve: list[dict], max_wrong_rate: float) -> dict:
    """The operating point: the most safe automation whose wrong-answer rate stays within the customer's limit."""
    ok = [p for p in curve if p["wrong_rate"] <= max_wrong_rate]
    if not ok:  # nothing meets the bar: escalate everything
        return {"threshold": None, "automation_rate": 0.0, "wrong_rate": 0.0, "escalation_rate": 1.0,
                "precision_of_auto_answers": 0.0, "meets_target": False}
    # same automation: fewer wrong answers first, then the stricter threshold
    best = max(ok, key=lambda p: (p["automation_rate"], -p["wrong_rate"], p["threshold"]))
    return best | {"meets_target": True}


def monthly_value(point: dict, usd_per_question: float | None, a: dict) -> dict:
    """Monthly cost today vs with the assistant, in yen. Every input is an assumption, stated in a."""
    q = a["questions_per_month"]
    analyst_yen_per_min = a["analyst_yen_per_hour"] / 60
    today = q * a["analyst_minutes_per_question"] * analyst_yen_per_min  # today: an analyst answers every question
    # with the assistant: analysts answer the escalated questions, ...
    escalated = q * point["escalation_rate"] * a["analyst_minutes_per_question"] * analyst_yen_per_min
    # ... each wrong automatic answer has a cost (a decision made on a wrong number), ...
    wrong = q * point["wrong_rate"] * a["cost_per_wrong_answer_yen"]
    # ... and the model runs on every question, escalated or not (None: a model without a price)
    ai = q * usd_per_question * a["yen_per_usd"] if usd_per_question is not None else None
    with_ai = escalated + wrong + (ai or 0.0)
    return {"cost_today_yen": round(today), "cost_with_ai_yen": round(with_ai),
            "analyst_cost_escalated_yen": round(escalated), "wrong_answer_cost_yen": round(wrong),
            "ai_cost_yen": round(ai) if ai is not None else None,
            "monthly_saving_yen": round(today - with_ai),
            "analyst_hours_saved": round(q * (1 - point["escalation_rate"]) * a["analyst_minutes_per_question"] / 60),
            "ai_cost_missing": ai is None}


def summarize(records: list[dict], a: dict, guard: str = "mismatch") -> dict:
    """One evaluation in business terms: the policy curve, the chosen point, cost per question, monthly value."""
    curve = policy_curve(records, guard=guard)
    point = choose(curve, a["max_wrong_rate"])
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    # an average only when every record has a cost: an average over the priced ones would hide the missing cost
    usd_per_q = sum(costs) / len(costs) if len(costs) == len(records) else None
    return {"curve": curve, "chosen": point, "usd_per_question": usd_per_q,
            "value": monthly_value(point, usd_per_q, a)}


def guard_effect(records: list[dict], threshold: float = 1.0, guard: str = "mismatch") -> dict:
    """What the guardrail did among the answers confidence alone would have sent out.

    prevented: confident, wrong, blocked (a wrong number that no longer reaches a manager)
    false_alarms: confident, correct, blocked (automation lost to the guard)
    missed: confident, wrong, not blocked (wrong for some other reason, such as a wrong filter)
    """
    confident = [r for r in records if answers(r, threshold, "off")]  # what confidence alone would send out
    blocked = [r for r in confident if guard_blocks(r.get("guard_verdict", "n/a"), guard)]
    # guard_precision: share of blocks that were wrong answers; guard_recall: share of confident wrong answers blocked
    prevented = sum(not r["correct"] for r in blocked)
    wrong = sum(not r["correct"] for r in confident)
    return {"confident_answers": len(confident), "confident_wrong": wrong, "blocked": len(blocked),
            "prevented": prevented, "false_alarms": len(blocked) - prevented, "missed": wrong - prevented,
            "guard_precision": prevented / len(blocked) if blocked else None,
            "guard_recall": prevented / wrong if wrong else None}
