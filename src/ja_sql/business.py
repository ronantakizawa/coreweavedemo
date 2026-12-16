"""Turn per-question evaluation records into business measures.

Per question we know: was the SQL correct, how many of the agent's samples agreed, and what it cost. The agent sends
its answer when its samples agree (all 3 by default: agent.decide's threshold) and it has SQL; otherwise a person
answers the question. That gives, as shares of all questions:
  accuracy          the answer was correct (sent or not: what the evaluation scores)
  escalation rate   the question went to a person (the samples split, or there is no SQL)
  wrong rate        the answer went out and was wrong (it reaches a manager unchecked)
Priced with the assumptions in business_assumptions.json: answering every question by hand, as today, against the
analyst time the escalated questions still take, the cost of the wrong answers and the AI cost.

A record is one question's row in results/*.jsonl, written by run_eval.py: correct, confidence, sql, finished,
cost_usd. Everything here is arithmetic on those rows, with no model calls. run_eval.py logs summarize() with each
evaluation; the console's business page and the W&B Report compute it from the same files.

One record, with the fields used here (the row has more):
  "correct": true                    its SQL returned the gold result (scorers.execution_accuracy)
  "confidence": 0.6666666666666666   the share of the 3 samples in the largest group whose result rows agree
                                     (agent.vote), so 1/3, 2/3 or 1; a failed sample still counts in the 3
  "sql": "SELECT ..."                the final query of the answer shown; empty if it has none
  "finished": true                   that sample ended with a text answer (not at the step limit or on empty replies)
  "cost_usd": 0.0008                 the AI cost of the question, all 3 samples at list prices (None: no price)

A worked example (made-up numbers; running the functions below on them gives exactly these results).
100 questions, 3 samples each:
   85 at confidence 1     (all 3 samples agree)   85 right
   10 at confidence 2/3   (2 of the 3 agree)       9 right, 1 wrong
    5 at confidence 1/3   (no two agree)           2 right, 3 wrong
outcome() with the default rule (all 3 agree): the 85 agreed answers go out, all right; 15 questions go to a person.
Accuracy 96% (85 + 9 + 2 right of 100), escalation 15%, wrong 0%.
monthly_value() of that, with business_assumptions.json as it stands (1,000 questions a month, 30 analyst minutes
each at ¥6,000 an hour = ¥100 a minute, ¥50,000 per wrong answer, ¥155 per $) and $0.001 of AI a question:
   today          1,000 questions × 30 min × ¥100                         = ¥3,000,000
   with the AI    150 escalated (15%) × 30 min × ¥100     = ¥450,000
                + 0 wrong answers (0%) × ¥50,000           = ¥0
                + 1,000 questions × $0.001 × ¥155          = ¥155       = ¥450,155
   saving ¥2,549,845 a month; analyst hours saved: 850 answers sent × 30 min = 425 hours
"""
import json
from pathlib import Path


def load_assumptions(path: Path) -> dict:
    """business_assumptions.json: question volume, analyst minutes and pay, the cost of a wrong answer and the exchange
    rate. Invented for the demo customer; the customer's numbers replace them."""
    # The keys, with the file's values now: questions_per_month 1,000; analyst_minutes_per_question 30;
    # analyst_yen_per_hour 6,000; cost_per_wrong_answer_yen 50,000; yen_per_usd 155. "_note" is for people: no code
    # reads it.
    return json.loads(path.read_text(encoding="utf-8"))


def sends(r: dict, threshold: float = 1.0) -> bool:
    """Does the agent send this answer, rather than hand the question to a person? The rule agent.decide applies.

    Three conditions, all needed: there is SQL (an answer with no query has nothing to check it against); at least the
    threshold share of the samples agree (1.0: all of them); and the run finished, ending with a text answer rather
    than at the step limit or on empty replies. The 1e-3 tolerance lets a 2/3 vote, stored as 0.6666666666666666, meet
    a threshold written as 0.6667. A missing field takes the value that changes nothing: no confidence counts as 0
    (never sent), no finished field (older records) as finished.
    """
    return bool(r.get("sql")) and r.get("confidence", 0.0) >= threshold - 1e-3 and r.get("finished", True)


def outcome(records: list[dict], threshold: float = 1.0) -> dict:
    """The answer rule on these records, each rate a share of all questions: accuracy, escalated, and wrong answers sent.

    In the module docstring's example: accuracy 0.96, escalation 0.15, wrong 0.0. Escalation and wrong answers trade
    off through the threshold: a 2-of-3 rule there (0.6667) sends 95 answers, so 5% escalated and 1% wrong.
    """
    n = len(records)
    sent = [r for r in records if sends(r, threshold)]
    return {"threshold": threshold, "accuracy": sum(r["correct"] for r in records) / n,
            "escalation_rate": (n - len(sent)) / n, "wrong_rate": sum(not r["correct"] for r in sent) / n}


def monthly_value(point: dict, usd_per_question: float | None, a: dict) -> dict:
    """Monthly cost today vs with the agent, in yen, for an outcome() point. Every input is an assumption, stated in a.
    """
    # The worked numbers in the comments below are the module docstring's example: all 3 agree (15% escalated, 0%
    # wrong), $0.001 of AI a question and business_assumptions.json as it stands.
    q = a["questions_per_month"]
    analyst_yen_per_min = a["analyst_yen_per_hour"] / 60  # ¥6,000 an hour = ¥100 a minute
    today = q * a["analyst_minutes_per_question"] * analyst_yen_per_min  # today: an analyst answers every question
    # (1,000 questions × 30 minutes × ¥100 = ¥3,000,000)
    # with the agent: analysts answer the escalated questions, ...
    # (each takes an analyst as long as today: no credit for the draft they can see; 150 × 30 × ¥100 = ¥450,000)
    escalated = q * point["escalation_rate"] * a["analyst_minutes_per_question"] * analyst_yen_per_min
    # ... each wrong answer sent has a cost (a decision made on a wrong number), ...
    # (a flat amount per wrong answer, whatever the question: 0 × ¥50,000 = ¥0)
    wrong = q * point["wrong_rate"] * a["cost_per_wrong_answer_yen"]
    # ... and the model runs on every question, escalated or not (None: a model without a price)
    # (1,000 × $0.001 × ¥155 = ¥155: small next to analyst time)
    ai = q * usd_per_question * a["yen_per_usd"] if usd_per_question is not None else None
    with_ai = escalated + wrong + (ai or 0.0)  # ¥450,000 + ¥0 + ¥155 = ¥450,155
    # Rounded to whole yen and hours for display. monthly_saving_yen (¥2,549,845 here) is negative when the agent
    # costs more than it saves, as when it sends nothing. analyst_hours_saved counts every answer sent, right or wrong,
    # since no analyst touched either (850 × 30 minutes = 425 hours); the wrong ones aren't free, though: their cost
    # is wrong_answer_cost_yen. ai_cost_missing flags a saving without the AI's cost.
    return {"cost_today_yen": round(today), "cost_with_ai_yen": round(with_ai),
            "analyst_cost_escalated_yen": round(escalated), "wrong_answer_cost_yen": round(wrong),
            "ai_cost_yen": round(ai) if ai is not None else None,
            "monthly_saving_yen": round(today - with_ai),
            "analyst_hours_saved": round(q * (1 - point["escalation_rate"]) * a["analyst_minutes_per_question"] / 60),
            "ai_cost_missing": ai is None}


def summarize(records: list[dict], a: dict, threshold: float = 1.0) -> dict:
    """One evaluation in business terms: the answer rule's outcome, the AI cost per question, the monthly value."""
    point = outcome(records, threshold)
    # the AI cost per question: the model runs on every question, so it is the mean over all records, and only when
    # every record has a cost (an average over the priced ones would hide the missing cost)
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    usd_per_q = sum(costs) / len(costs) if len(costs) == len(records) else None
    # run_eval.py logs "outcome" and "value" as each evaluation's biz/* summary metrics; the W&B Report and the
    # console's business page call this function on the same files
    return {"outcome": point, "usd_per_question": usd_per_q, "value": monthly_value(point, usd_per_q, a)}
