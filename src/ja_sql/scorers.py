"""Weave scorers. Each one takes the model output plus dataset columns by name."""
import re

import weave

from .agent import db_path
from .sqlcheck import nontrivial, run_sql, same_result_lenient

_DATE = re.compile(r"'(\d{4}-\d{2}-\d{2})'")
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def failure_type(output: dict, gold_sql: str, gold_rows, correct: bool) -> str:
    """Heuristic failure category, used for the failure-analysis view and to steer the next fix."""
    if correct:
        return "ok"
    if not output.get("sql"):
        return "no_sql" if output.get("tool_errors", 0) == 0 else "sql_error"
    pred_dates, gold_dates = set(_DATE.findall(output["sql"])), set(_DATE.findall(gold_sql))
    if gold_dates and pred_dates != gold_dates:
        return "wrong_date_range"
    rows = output.get("rows") or []
    if len(rows) == 1 and len(gold_rows) == 1 and len(rows[0]) == 1 and isinstance(gold_rows[0][0], float):
        p, g = rows[0][0], gold_rows[0][0]
        if isinstance(p, (int, float)) and g and abs(p / (g * 100) - 1) < 1e-3:
            return "ratio_as_percent"
    return "wrong_result"


@weave.op
def execution_accuracy(output: dict, gold_sql: str, ordered: bool, db: str, category: str = "") -> dict:
    """Correct when the agent's final SQL returns the same result set as the gold SQL
    (column order ignored; a top-k answer may list only the names)."""
    path = db_path(db)
    gold_rows, _, gerr = run_sql(path, gold_sql)
    assert gerr is None and nontrivial(gold_rows), f"bad gold SQL: {gerr}"
    pred_rows = None
    if output.get("sql"):
        pred_rows, _, _ = run_sql(path, output["sql"])
    correct = same_result_lenient(gold_rows, pred_rows, ordered, category)
    return {"correct": correct, "failure_type": failure_type(output, gold_sql, gold_rows, correct)}


def _numbers(text: str) -> list[float]:
    out = []
    for tok in _NUM.findall(text or ""):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            pass
    return out


@weave.op
def answer_grounded(output: dict) -> dict:
    """Every number of 3+ significant digits in the prose answer must appear in the SQL result.

    Catches answers that state numbers the query never returned (hallucinated or mis-copied).
    Years and quarter numbers are excluded by ignoring values 1..12 and 2000..2100.
    """
    answer = (output.get("auto_answer") or output.get("answer") or "").split("```")[0]
    values = {round(float(v), 4) for r in (output.get("rows") or []) for v in r if isinstance(v, (int, float))}
    values |= {round(v * 100, 2) for v in list(values)}  # allow a ratio quoted as a percentage
    claimed = [n for n in _numbers(answer) if not (1 <= n <= 12 or 2000 <= n <= 2100)]
    unmatched = [n for n in claimed if not any(abs(n - v) <= max(0.005, abs(v) * 1e-3) for v in values)]
    return {"grounded": bool(answer) and not unmatched, "unmatched_numbers": unmatched[:5]}


@weave.op
def efficiency(output: dict) -> dict:
    """Cost and speed proxies; Weave averages them across the dataset."""
    keys = ("steps", "tool_calls", "tool_errors", "truncated", "recovered_tool_calls", "empty_replies",
            "input_tokens", "output_tokens", "latency_s")
    return {k: output.get(k, 0) for k in keys} | {"finished": output.get("finished", False)}


# The same definition is pasted into the custom Signal in the Weave UI, so this offline check measures
# how well that Signal agrees with ground truth before anyone relies on it in production.
JUDGE_DEFINITION = (
    "The assistant answered a business question from a SQL query result. Tag the turn "
    "'likely-wrong' if the query clearly does not match the question: wrong period (for example a "
    "calendar year when the question says 年度, 上期, 下期 or 四半期), wrong filter, wrong grouping, "
    "or a number in the answer that the query result does not support. Otherwise answer 'ok'."
)


@weave.op
async def judge_likely_wrong(output: dict, question: str, judge_client=None, judge_model: str = "") -> dict:
    """LLM judge with the Signal's definition. Returns {"flagged": bool}."""
    if judge_client is None:
        return {"flagged": None}
    content = (f"{JUDGE_DEFINITION}\n\nQuestion: {question}\nSQL: {output.get('sql')}\n"
               f"Result (first rows): {str((output.get('rows') or [])[:5])}\nAnswer: {output.get('answer')}\n\n"
               "Reply with exactly one word: likely-wrong or ok.")
    # Room for a reasoning model's thinking (it counts toward the limit); the verdict is the last word.
    r = await judge_client.chat.completions.create(model=judge_model, temperature=0.0, max_completion_tokens=1024,
                                                   messages=[{"role": "user", "content": content}])
    return {"flagged": "likely-wrong" in (r.choices[0].message.content or "").lower()}


SCORERS = [execution_accuracy, answer_grounded, efficiency]
