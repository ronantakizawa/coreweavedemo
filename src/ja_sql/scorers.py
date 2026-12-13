"""Weave scorers. Each one takes the model output plus dataset columns by name.

They are weave.op functions, so each score is a traced call with its inputs. run_eval.py logs them for every
question through EvaluationLogger (judge_likely_wrong only with --judge); train_sft_serverless.py (validation) and
the console use execution_accuracy alone.
"""
import re

import weave

from .agent import db_path
from .sqlcheck import nontrivial, run_sql, same_result_lenient

_DATE = re.compile(r"'(\d{4}-\d{2}-\d{2})'")  # a quoted full date in SQL
# a number in prose: a sign, thousands commas, decimals (-1,234.5). A "-" right after a digit separates a range
# (4月1-15日), so it isn't read as a minus sign, and a match never starts inside a decimal.
_NUM = re.compile(r"(?<![\d.])-?\d[\d,]*(?:\.\d+)?")
# a date in prose: 2024-04-01 with any dash models write (ASCII, or U+2010-U+2013 such as the non-breaking
# hyphen gpt-oss-120b uses) or a slash, and 2024年4月1日 / 4月1日, spaces allowed (2025年3月 31日) and a range of
# days included (4月1-15日, 4月1〜15日)
_PROSE_DATE = re.compile(r"\d{4}[-/\u2010-\u2013]\d{1,2}[-/\u2010-\u2013]\d{1,2}"
                         r"|(?:\d{4}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}(?:\s*[-~〜～\u2010-\u2013]\s*\d{1,2})?\s*日")


def failure_type(output: dict, gold_sql: str, gold_rows, correct: bool) -> str:
    """Heuristic failure category, used for the failure-analysis view and to steer the next fix."""
    if correct:
        return "ok"
    if not output.get("sql"):  # no query returned data: some failed (sql_error), or none failed (no_sql)
        return "no_sql" if output.get("tool_errors", 0) == 0 else "sql_error"
    # the full dates in the SQL differ from the gold's: most often a misread period (年度 read as the calendar year)
    pred_dates, gold_dates = set(_DATE.findall(output["sql"])), set(_DATE.findall(gold_sql))
    if gold_dates and pred_dates != gold_dates:
        return "wrong_date_range"
    rows = output.get("rows") or []
    # one value, 100 times the gold ratio (within 0.1%): a percentage where the question asks for a decimal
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
    # Both queries run again on the database, so the score depends only on the agent's final SQL. A gold query
    # that fails or returns nothing raises instead of scoring (run_eval.py records a scorer_error); make_data.py
    # drops such questions when it builds the splits.
    gold_rows, _, gerr = run_sql(path, gold_sql)
    assert gerr is None and nontrivial(gold_rows), f"bad gold SQL: {gerr}"
    pred_rows = None
    if output.get("sql"):
        pred_rows, _, _ = run_sql(path, output["sql"])
    correct = same_result_lenient(gold_rows, pred_rows, ordered, category)
    return {"correct": correct, "failure_type": failure_type(output, gold_sql, gold_rows, correct)}


def _numbers(text: str) -> list[float]:
    """Every number in a text, thousands commas removed."""
    out = []
    for tok in _NUM.findall(text or ""):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            pass
    return out


@weave.op
def answer_grounded(output: dict) -> dict:
    """Every number in the prose answer must appear in the SQL result, except values from 1 to 12 and 2000 to 2100.

    Catches answers that state numbers the query never returned (hallucinated or mis-copied).
    The two skipped ranges are for months and quarter numbers (1..12) and years (2000..2100). Any value in them is
    skipped, so a wrong count of 7 or a wrong total of 2,050 goes unchecked. Dates in the prose (2024-04-01,
    2024年4月1日) are set aside first: read as numbers, a date's day (30, 31) is one the query never returned. Before
    this, an answer stating its period as 「2024-04-01 から 2025-03-31」 (gpt-oss-120b writes non-breaking hyphens)
    failed: 42.7% of gpt-oss-120b's factory answers were grounded, 98.3% with dates set aside (rescore_grounded.py).
    """
    # the model's own answer (even when a hand-off message replaced it), prose only: the SQL block after it holds
    # dates and constants
    answer = (output.get("auto_answer") or output.get("answer") or "").split("```")[0]
    values = {round(float(v), 4) for r in (output.get("rows") or []) for v in r if isinstance(v, (int, float))}
    values |= {round(v * 100, 2) for v in list(values)}  # allow a ratio quoted as a percentage
    claimed = [n for n in _numbers(_PROSE_DATE.sub(" ", answer)) if not (1 <= n <= 12 or 2000 <= n <= 2100)]
    # a match within 0.005, or within 0.1% for large values, so rounding in the prose is fine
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
    """LLM judge with the Signal's definition. Returns {"flagged": bool}.

    It sees what a production monitor would see: the question, the SQL, the first 5 result rows and the answer, but
    no gold SQL. run_eval.py compares its flags with execution accuracy (the judge's precision and recall).
    """
    if judge_client is None:  # no judge configured: no verdict (None), which is not the same as "ok"
        return {"flagged": None}
    content = (f"{JUDGE_DEFINITION}\n\nQuestion: {question}\nSQL: {output.get('sql')}\n"
               f"Result (first rows): {str((output.get('rows') or [])[:5])}\nAnswer: {output.get('answer')}\n\n"
               "Reply with exactly one word: likely-wrong or ok.")
    # Room for a reasoning model's thinking, which counts toward the token limit.
    r = await judge_client.chat.completions.create(model=judge_model, temperature=0.0, max_completion_tokens=1024,
                                                   messages=[{"role": "user", "content": content}])
    # flagged when "likely-wrong" appears anywhere in the reply text
    return {"flagged": "likely-wrong" in (r.choices[0].message.content or "").lower()}


# The scorers that need no extra arguments; judge_likely_wrong needs a judge client, so it isn't in the list.
SCORERS = [execution_accuracy, answer_grounded, efficiency]
