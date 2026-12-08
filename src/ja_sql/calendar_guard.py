"""年度 guardrail: check that the SQL's date range matches the period the Japanese question names.

Why it exists: the confidence signal (3 samples agree) catches uncertainty, not a shared misreading.
If a model reads 「2025年度」 as January-December, all 3 samples agree on the same wrong range and the
answer goes out "confidently wrong". This rule costs nothing per call and catches that case.

What it understands in the question (most specific first):
  YYYY年度第N四半期      Q1 = Apr-Jun ... Q4 = Jan-Mar of the next year
  YYYY年度上期 / 下期     Apr-Sep / Oct-Mar
  YYYY年度               Apr 1 - Mar 31
  令和N年M月             one month of year 2018+N
  YYYY年 (not 年度)       calendar year, Jan 1 - Dec 31

What it reads in the SQL: quoted date literals 'YYYY-MM-DD', 'YYYY-MM' and 'YYYY'. The covered range
runs from the earliest literal's start to the latest literal's end. It doesn't parse operators, so:
  - an exclusive day bound (< '2026-04-01') is accepted as the day after the expected end,
  - a month-end day that doesn't exist ('2025-06-31') is accepted as the end of that month,
  - an exclusive month bound (< '2026-04') can't be told from an inclusive one and is "unverifiable".

Verdicts:
  ok            the range matches
  mismatch      the range clearly differs (wrong start, or wrong end beyond the ambiguity above)
  unverifiable  the question names a period but the SQL has no readable date bounds, or only an
                ambiguous end
  n/a           the question names no period, or there is no SQL
"""
import calendar
import re
from datetime import date, timedelta

import weave

_Q = re.compile(r"(\d{4})年度第([1-4])四半期")
_H = re.compile(r"(\d{4})年度(上期|下期)")
_FY = re.compile(r"(\d{4})年度")
_REIWA = re.compile(r"令和(\d{1,2})年(\d{1,2})月")
_CY = re.compile(r"(\d{4})年(?!度)")
_LIT = re.compile(r"'(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?'")


def _month_end(y: int, m: int) -> date:
    return date(y, m, calendar.monthrange(y, m)[1])


def expected_range(question: str) -> tuple[date, date, str] | None:
    """The period the question asks about, as (first day, last day, kind), or None."""
    if m := _Q.search(question):
        fy, n = int(m[1]), int(m[2])
        y, mo = (fy, 3 * n + 1) if n < 4 else (fy + 1, 1)
        return date(y, mo, 1), _month_end(y, mo + 2), "quarter"
    if m := _H.search(question):
        fy = int(m[1])
        if m[2] == "上期":
            return date(fy, 4, 1), date(fy, 9, 30), "half_year"
        return date(fy, 10, 1), date(fy + 1, 3, 31), "half_year"
    if m := _FY.search(question):
        fy = int(m[1])
        return date(fy, 4, 1), date(fy + 1, 3, 31), "fiscal_year"
    if m := _REIWA.search(question):
        y, mo = 2018 + int(m[1]), int(m[2])
        if 1 <= mo <= 12:
            return date(y, mo, 1), _month_end(y, mo), "reiwa_month"
    if m := _CY.search(question):
        y = int(m[1])
        return date(y, 1, 1), date(y, 12, 31), "calendar_year"
    return None


def _literals(sql: str) -> list[tuple[str, int, int, int]]:
    """(granularity, y, m, d) for each quoted date literal. d may be an invalid day such as 31 in June."""
    out = []
    for y, m, d in _LIT.findall(sql):
        y = int(y)
        if not 1990 <= y <= 2100:
            continue
        if d:
            out.append(("day", y, int(m), int(d)))
        elif m:
            out.append(("month", y, int(m), 1))
        else:
            out.append(("year", y, 1, 1))
    return [lit for lit in out if 1 <= lit[2] <= 12]


def _start(lit) -> date:
    g, y, m, d = lit
    return date(y, m, min(d, calendar.monthrange(y, m)[1])) if g == "day" else date(y, m, 1)


def _end(lit) -> date:
    g, y, m, d = lit
    if g == "day":
        return date(y, m, min(d, calendar.monthrange(y, m)[1]))
    return _month_end(y, m) if g == "month" else date(y, 12, 31)


def calendar_check(question: str, sql: str | None) -> dict:
    exp = expected_range(question or "")
    if exp is None or not sql:
        return {"verdict": "n/a", "kind": exp[2] if exp else None}
    lo, hi, kind = exp
    lits = _literals(sql)
    base = {"kind": kind, "expected": [lo.isoformat(), hi.isoformat()]}
    if not lits:
        return base | {"verdict": "unverifiable", "reason": "no date literals in the SQL"}
    first = min(lits, key=_start)
    last = max(lits, key=_end)
    found = [_start(first).isoformat(), _end(last).isoformat()]
    if _start(first) != lo:
        return base | {"verdict": "mismatch", "found": found, "reason": "start date differs"}
    g, y, m, d = last
    if _end(last) == hi or (g == "day" and (y, m) == (hi.year, hi.month) and d >= hi.day):
        return base | {"verdict": "ok", "found": found}
    nxt = hi + timedelta(days=1)
    if g == "day" and _start(last) == nxt:
        return base | {"verdict": "ok", "found": found, "reason": "exclusive end bound"}
    if g == "month" and (y, m) == (nxt.year, nxt.month):
        return base | {"verdict": "unverifiable", "found": found, "reason": "month bound may be exclusive"}
    return base | {"verdict": "mismatch", "found": found, "reason": "end date differs"}


GUARD_MODES = ("off", "mismatch", "strict")


def guard_blocks(verdict: str, mode: str) -> bool:
    """mismatch: escalate clear mismatches. strict: also escalate unverifiable ranges."""
    if mode == "off":
        return False
    return verdict == "mismatch" or (mode == "strict" and verdict == "unverifiable")


class CalendarGuardrail(weave.Scorer):
    """The same check as a Weave scorer, so call.apply_scorer stores the verdict on each trace."""
    mode: str = "mismatch"

    @weave.op
    def score(self, *, output: dict, question: str) -> dict:
        res = calendar_check(question, (output or {}).get("sql"))
        return res | {"passed": not guard_blocks(res["verdict"], self.mode)}
