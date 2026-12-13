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

One record, with the fields used here (the row has more):
  "correct": true                    its SQL returned the gold result (scorers.execution_accuracy)
  "confidence": 0.6666666666666666   the share of the 3 samples in the largest group whose result rows agree
                                     (agent.vote), so 1/3, 2/3 or 1; a failed sample still counts in the 3
  "sql": "SELECT ..."                the final query of the answer shown; empty if it has none
  "finished": true                   that sample ended with a text answer (not at the step limit or on empty replies)
  "guard_verdict": "ok"              calendar_guard.calendar_check's verdict, stored even when the guard is off
  "cost_usd": 0.0008                 the AI cost of the question, all 3 samples at list prices (None: no price)

A worked example (made-up numbers; running the functions below on them gives exactly these results).
100 questions, 3 samples each:
   85 at confidence 1     (all 3 samples agree)   85 right
   10 at confidence 2/3   (2 of the 3 agree)       9 right, 1 wrong
    5 at confidence 1/3   (no two agree)           2 right, 3 wrong
policy_curve() scores each threshold; every rate is a share of all 100 questions:
   threshold    answered   automation   wrong   escalated   precision
   1            85         85%          0%      15%         100%    (85 of 85)
   2/3          95         94%          1%       5%         98.9%   (94 of 95)
   1/3 and 0    100        96%          4%       0%         96%     (96 of 100)
choose() with the customer's limit at 1%: threshold 2/3 (94% automated, 1% wrong). At 0.5%: threshold 1 (85%).
monthly_value() at threshold 2/3, with business_assumptions.json as it stands (1,000 questions a month, 30 analyst
minutes each at ¥6,000 an hour = ¥100 a minute, ¥50,000 per wrong answer, ¥155 per $) and $0.001 of AI a question:
   today          1,000 questions × 30 min × ¥100                         = ¥3,000,000
   with the AI    50 escalated (5%) × 30 min × ¥100       = ¥150,000
                + 10 wrong answers (1%) × ¥50,000          = ¥500,000
                + 1,000 questions × $0.001 × ¥155          = ¥155       = ¥650,155
   saving ¥2,349,845 a month; analyst hours saved: 950 automatic answers × 30 min = 475 hours
"""
import json
from pathlib import Path

from .calendar_guard import guard_blocks

def load_assumptions(path: Path) -> dict:
    """business_assumptions.json: question volume, analyst minutes and pay, the cost of a wrong answer, the
    wrong-answer limit and the exchange rate. Invented for the demo customer; the customer's numbers replace them."""
    # The keys, with the file's values now: questions_per_month 1,000; analyst_minutes_per_question 30;
    # analyst_yen_per_hour 6,000; cost_per_wrong_answer_yen 50,000; max_wrong_rate 0.01 (1% of all questions,
    # escalated ones included); yen_per_usd 155. "_note" is for people: no code reads it.
    return json.loads(path.read_text(encoding="utf-8"))


def answers(r: dict, t: float, guard: str = "mismatch") -> bool:
    """Would the agent answer this question automatically at threshold t with this guard mode?

    The same rule as agent.decide. Thresholds come from rounded confidences (0.6667): the 1e-3 tolerance keeps a 2/3
    vote at the 2/3 threshold. Older records have no finished field (taken as finished) or guard verdict (n/a).
    """
    # Four conditions, all needed:
    #   1. There is SQL. An answer with no query has nothing to check it against, so an analyst takes it.
    #   2. The vote reaches the threshold. policy_curve() rounds its thresholds to 4 places: a 2/3 vote is stored as
    #      0.6666666666666666 and its threshold is round(2/3, 4) = 0.6667, so the plain test 0.66666... >= 0.6667
    #      fails and a 2/3 vote would miss its own threshold. With the 1e-3 tolerance the test is
    #      0.66666... >= 0.6657, which passes. The gap between possible votes (1/3) is far larger than 1e-3.
    #   3. The run finished: the answer shown ended with a text answer, not at the step limit or on empty replies.
    #   4. The 年度 guardrail lets it through. guard_blocks(): "off" blocks nothing; "mismatch" (the default) blocks
    #      SQL whose date range differs from the period the question names; "strict" also blocks SQL whose range it
    #      can't read ("unverifiable").
    # A missing field takes the value that changes nothing: no confidence counts as 0 (never answered), no finished
    # field as finished, no guard verdict as "n/a" (never blocked).
    return bool(r.get("sql")) and r.get("confidence", 0.0) >= t - 1e-3 and r.get("finished", True) and \
        not guard_blocks(r.get("guard_verdict", "n/a"), guard)


def policy_curve(records: list[dict], thresholds=None, guard: str = "mismatch") -> list[dict]:
    """One point per distinct confidence value seen (with n=3 samples: 1/3, 2/3, 1), plus 0."""
    n = len(records)
    # The candidate thresholds: only a confidence that occurs can change a decision. With 3 samples the confidences
    # are 1/3, 2/3 and 1, and any t in between answers the same questions as the next value up (t = 0.8 answers
    # exactly what t = 1 answers). 0 means "answer everything that has SQL"; it differs from 1/3 only when some
    # records have confidence 0 (no sample returned a usable result).
    if thresholds is None:
        thresholds = sorted({0.0} | {round(r.get("confidence", 0.0), 4) for r in records})
    out = []
    for t in thresholds:
        # the questions answered automatically at this threshold, and how many of those are right
        answered = [r for r in records if answers(r, t, guard)]
        right = sum(r["correct"] for r in answered)
        # Every rate is a share of all n questions, so automation + wrong + escalation = 1. The precision is the
        # share of automatic answers that are right.
        # The module docstring's example at t = 2/3: 95 answered, 94 right, so automation 94/100, wrong 1/100,
        # escalation 5/100 and precision 94/95. A lower t answers more questions (automation and wrong answers both
        # rise); a higher t answers fewer (both fall). The curve is that trade-off; choose() picks the point.
        out.append({"threshold": t,
                    "automation_rate": right / n,
                    "wrong_rate": (len(answered) - right) / n,
                    "escalation_rate": (n - len(answered)) / n,
                    "precision_of_auto_answers": right / len(answered) if answered else 0.0})
    return out


def choose(curve: list[dict], max_wrong_rate: float) -> dict:
    """The operating point: the most safe automation whose wrong-answer rate stays within the customer's limit."""
    # The limit is a filter, not a weight: a point keeps its wrong answers at or under the limit, or it is out.
    # The rate counts all questions: 1% means at most 1 wrong answer per 100 questions asked, not per 100 answered.
    # In the module docstring's example, the 1% limit keeps the points at 1 (0% wrong) and 2/3 (exactly 1%).
    ok = [p for p in curve if p["wrong_rate"] <= max_wrong_rate]
    if not ok:  # nothing meets the bar: escalate everything
        # No threshold: every question goes to an analyst, as today, and the AI still ran on each one. So
        # monthly_value() of this point is a small loss: minus the AI cost (−¥155 in the example's numbers).
        return {"threshold": None, "automation_rate": 0.0, "wrong_rate": 0.0, "escalation_rate": 1.0,
                "precision_of_auto_answers": 0.0, "meets_target": False}
    # same automation: fewer wrong answers first, then the stricter threshold
    # The most safe automation wins: 2/3 (94%) over 1 (85%) in the example. Two points can automate the same right
    # answers while one also lets a wrong one through, so fewer wrong answers break the tie, and if those are equal
    # too, the higher threshold: the more cautious rule for the same result.
    best = max(ok, key=lambda p: (p["automation_rate"], -p["wrong_rate"], p["threshold"]))
    return best | {"meets_target": True}


def monthly_value(point: dict, usd_per_question: float | None, a: dict) -> dict:
    """Monthly cost today vs with the assistant, in yen. Every input is an assumption, stated in a."""
    # The worked numbers in the comments below are the module docstring's example: threshold 2/3 (5% escalated,
    # 1% wrong), $0.001 of AI a question and business_assumptions.json as it stands.
    q = a["questions_per_month"]
    analyst_yen_per_min = a["analyst_yen_per_hour"] / 60  # ¥6,000 an hour = ¥100 a minute
    today = q * a["analyst_minutes_per_question"] * analyst_yen_per_min  # today: an analyst answers every question
    # (1,000 questions × 30 minutes × ¥100 = ¥3,000,000)
    # with the assistant: analysts answer the escalated questions, ...
    # (each takes an analyst as long as today: no credit for the draft they can see; 50 × 30 × ¥100 = ¥150,000)
    escalated = q * point["escalation_rate"] * a["analyst_minutes_per_question"] * analyst_yen_per_min
    # ... each wrong automatic answer has a cost (a decision made on a wrong number), ...
    # (a flat amount per wrong answer, whatever the question: 10 × ¥50,000 = ¥500,000)
    wrong = q * point["wrong_rate"] * a["cost_per_wrong_answer_yen"]
    # ... and the model runs on every question, escalated or not (None: a model without a price)
    # (1,000 × $0.001 × ¥155 = ¥155: small next to analyst time)
    ai = q * usd_per_question * a["yen_per_usd"] if usd_per_question is not None else None
    with_ai = escalated + wrong + (ai or 0.0)  # ¥150,000 + ¥500,000 + ¥155 = ¥650,155
    # Rounded to whole yen and hours for display. monthly_saving_yen (¥2,349,845 here) is negative when the assistant
    # costs more than it saves, as for a point that escalates everything. analyst_hours_saved counts every automatic
    # answer, right or wrong, since no analyst touched either (950 × 30 minutes = 475 hours); the wrong ones aren't
    # free, though: their cost is wrong_answer_cost_yen. ai_cost_missing flags a saving without the AI's cost.
    return {"cost_today_yen": round(today), "cost_with_ai_yen": round(with_ai),
            "analyst_cost_escalated_yen": round(escalated), "wrong_answer_cost_yen": round(wrong),
            "ai_cost_yen": round(ai) if ai is not None else None,
            "monthly_saving_yen": round(today - with_ai),
            "analyst_hours_saved": round(q * (1 - point["escalation_rate"]) * a["analyst_minutes_per_question"] / 60),
            "ai_cost_missing": ai is None}


def summarize(records: list[dict], a: dict, guard: str = "mismatch") -> dict:
    """One evaluation in business terms: the policy curve, the chosen point, cost per question, monthly value."""
    # 1. every candidate threshold, scored on these records with this guard mode
    curve = policy_curve(records, guard=guard)
    # 2. the customer's limit (max_wrong_rate, 1% in the file) picks the operating point
    point = choose(curve, a["max_wrong_rate"])
    # 3. the AI cost per question: the model runs on every question, so it is the mean over all records
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    # an average only when every record has a cost: an average over the priced ones would hide the missing cost
    usd_per_q = sum(costs) / len(costs) if len(costs) == len(records) else None
    # 4. the operating point priced with the assumptions. run_eval.py logs "chosen" and "value" as each evaluation's
    #    biz/* summary metrics; the W&B Report and the console's business page call this function on the same files.
    return {"curve": curve, "chosen": point, "usd_per_question": usd_per_q,
            "value": monthly_value(point, usd_per_q, a)}


def guard_effect(records: list[dict], threshold: float = 1.0, guard: str = "mismatch") -> dict:
    """What the guardrail did among the answers confidence alone would have sent out.

    prevented: confident, wrong, blocked (a wrong number that no longer reaches a manager)
    false_alarms: confident, correct, blocked (automation lost to the guard)
    missed: confident, wrong, not blocked (wrong for some other reason, such as a wrong filter)
    """
    # The baseline is what confidence alone would send out at this threshold (guard "off"). The guardrail can only
    # take answers out of that set, never add one, so each blocked answer is a save or a loss. For example:
    #   prevented     all 3 samples read 2025年度 as January to December: confident, wrong, and the guard sees the
    #                 range differ from April to March
    #   false_alarms  a correct query the guard misreads: 「2025年4月1-15日」 is taken as the whole year 2025, so the
    #                 right April 1-15 range looks like a mismatch ("strict" also blocks correct SQL with no
    #                 readable dates)
    #   missed        a confident wrong answer whose dates are fine, such as a wrong join or the wrong plant
    # The W&B Report calls this at each run's chosen threshold (summarize()["chosen"]["threshold"]).
    confident = [r for r in records if answers(r, threshold, "off")]  # what confidence alone would send out
    blocked = [r for r in confident if guard_blocks(r.get("guard_verdict", "n/a"), guard)]
    # guard_precision: share of blocks that were wrong answers; guard_recall: share of confident wrong answers blocked
    # (None when there is nothing to divide by: no blocks, or no confident wrong answers)
    prevented = sum(not r["correct"] for r in blocked)
    wrong = sum(not r["correct"] for r in confident)
    return {"confident_answers": len(confident), "confident_wrong": wrong, "blocked": len(blocked),
            "prevented": prevented, "false_alarms": len(blocked) - prevented, "missed": wrong - prevented,
            "guard_precision": prevented / len(blocked) if blocked else None,
            "guard_recall": prevented / wrong if wrong else None}
