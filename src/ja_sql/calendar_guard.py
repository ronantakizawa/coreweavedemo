"""年度 guardrail: check that the SQL's date range matches the period the Japanese question names.

Why it exists: the confidence signal (3 samples agree) catches uncertainty, not a shared misreading.
If a model reads 「2025年度」 as January-December, all 3 samples agree on the same wrong range and the
answer goes out "confidently wrong". This rule costs nothing per call and catches that case.

What it understands in the question (most specific first). Only one closed period is checked; a question with a
range (から, まで, 〜, の間), an open bound (以降, 以前), more than one year, or a hint that defines the terms
(「（参考: ...）」, as in BIRD) gets n/a, rather than a wrong expectation:
  YYYY年度第N四半期      Q1 = Apr-Jun ... Q4 = Jan-Mar of the next year
  YYYY年度上期 / 下期     Apr-Sep / Oct-Mar
  YYYY年度               Apr 1 - Mar 31
  令和N年M月             one month of year 2018+N
  YYYY年M月D日           one day
  YYYY年M月              one month
  YYYY年 (not 年度)       calendar year, Jan 1 - Dec 31

What it reads in the SQL: quoted date literals ('YYYY-MM-DD', optionally with a time, 'YYYY-MM', 'YYYY'), the
operator each one is compared with (BETWEEN ... AND, <, <=, >, >=, =), and whether the SQL cuts dates to a month or
year (strftime('%Y-%m'), strftime('%Y'), substr). That decides which days a bound really covers:
  - a day bound: < excludes the day, <= / BETWEEN / = include it;
  - a month or year bound compared with full dates ('2026-03-15' sorts after '2026-03') excludes its own month or year
    as an upper bound and includes it as a lower bound: BETWEEN '2025-04' AND '2026-03' silently drops March;
  - with the dates cut to months or years, the bounds compare whole months or years; so does an equality with a bare
    month or year (the column holds months or years: against full dates it would match nothing).

Verdicts:
  ok            the range matches
  mismatch      the range differs (start, end, an open end, or nothing matched)
  unverifiable  the question names a period but the SQL has no readable date bounds
  n/a           the question names no checkable period, or there is no SQL
"""
import calendar
import re
from datetime import date, timedelta

import weave

_Q = re.compile(r"(\d{4})年度第([1-4])四半期")
_H = re.compile(r"(\d{4})年度(上期|下期)")
_FY = re.compile(r"(\d{4})年度")
_REIWA = re.compile(r"令和(\d{1,2})年(\d{1,2})月")
_DAY = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
_MONTH = re.compile(r"(\d{4})年(\d{1,2})月(?!\d)")
_CY = re.compile(r"(\d{4})年(?!度)")
_YEAR = re.compile(r"(\d{4})年")
# a range, an open bound or a period between two dates: not one closed period
_RANGE = ("から", "まで", "以降", "以前", "以後", "より前", "より後", "〜", "～", "~", "の間", "期間", "にかけて", "終了",
          "開始", "時点", "以来")
# a hint that defines the terms (BIRD's evidence, 「（参考: ...）」) is the authority on the period: the guard defers
_HINT = re.compile(r"[（(]\s*参考\s*[:：]")
# the month filtered as its own field (strftime('%m', d) = '07', substr(d, 6, 2) = '07'): not readable as a date range
_MONTH_PART = re.compile(r"strftime\s*\(\s*'%m'|substr(?:ing)?\s*\([^()]*,\s*6\s*,\s*2\s*\)", re.I)
_OTHER_DATE = re.compile(r"\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}")  # a second date in another format (1991/6/13)
# 「2024年（1月〜12月）」 spells out the calendar year; it's not a range of years
_FULL_YEAR = re.compile(r"[（(]\s*1月\s*[〜～~\-－]\s*12月\s*[）)]")
_LIT = re.compile(r"'(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?(?:[ T][0-9:.]+)?'")
_TRUNC = re.compile(r"strftime\s*\(\s*'%Y(?:-%m)?'|substr(?:ing)?\s*\(", re.I)
_BETWEEN = re.compile(r"BETWEEN\s+('[^']*')\s+AND\s+('[^']*')", re.I)
_OP = re.compile(r"(<=|>=|<>|!=|<|>|=)\s*$")


def _month_end(y: int, m: int) -> date:
    return date(y, m, calendar.monthrange(y, m)[1])


def expected_range(question: str) -> tuple[date, date, str] | None:
    """The period the question asks about, as (first day, last day, kind), or None."""
    if _HINT.search(question):
        return None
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
    question = _FULL_YEAR.sub("", question)
    if len(set(_YEAR.findall(question))) != 1 or any(w in question for w in _RANGE) or _OTHER_DATE.search(question):
        return None
    if m := _DAY.search(question):
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
        if 1 <= mo <= 12 and 1 <= d <= calendar.monthrange(y, mo)[1]:
            return date(y, mo, d), date(y, mo, d), "day"
        return None
    if m := _MONTH.search(question):
        y, mo = int(m[1]), int(m[2])
        return (date(y, mo, 1), _month_end(y, mo), "month") if 1 <= mo <= 12 else None
    if m := _CY.search(question):
        y = int(m[1])
        return date(y, 1, 1), date(y, 12, 31), "calendar_year"
    return None


def _literals(sql: str) -> list[tuple[str, int, int, int, str]]:
    """(granularity, y, m, d, operator) for each quoted date literal; d may be invalid (31 in June). Operator: ge/le
    for the bounds of BETWEEN, else the comparison right before the literal (lt, le, gt, ge, eq), or ? if unknown."""
    ops = {}
    for m in _BETWEEN.finditer(sql):
        ops[m.start(1)], ops[m.start(2)] = "ge", "le"
    names = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "=": "eq"}
    out = []
    for m in _LIT.finditer(sql):
        y, mo, d = m.groups()
        y = int(y)
        if not 1990 <= y <= 2100:
            continue
        op = ops.get(m.start())
        if op is None:
            o = _OP.search(sql[:m.start()])
            op = names.get(o[1], "?") if o else "?"
        g = "day" if d else "month" if mo else "year"
        lit = (g, y, int(mo) if mo else 1, int(d) if d else 1, op)
        if 1 <= lit[2] <= 12:
            out.append(lit)
    return out


def _start(lit) -> date:
    g, y, m, d = lit[:4]
    return date(y, m, min(d, calendar.monthrange(y, m)[1])) if g == "day" else date(y, m, 1)


def _end(lit) -> date:
    g, y, m, d = lit[:4]
    if g == "day":
        return date(y, m, min(d, calendar.monthrange(y, m)[1]))
    return _month_end(y, m) if g == "month" else date(y, 12, 31)


def _first_day(lit, cut: bool) -> date:
    """The first day a lower bound (or an equality) lets through."""
    g, op = lit[0], lit[4]
    if g == "day":
        return _start(lit) + timedelta(days=1) if op == "gt" else _start(lit)
    # a month or year compared whole (dates cut to months/years): > skips it; compared with full dates it's included
    return _end(lit) + timedelta(days=1) if cut and op == "gt" else _start(lit)


def _last_day(lit, cut: bool) -> date:
    """The last day an upper bound (or an equality) lets through."""
    g, op = lit[0], lit[4]
    if g == "day":
        return _end(lit) - timedelta(days=1) if op == "lt" else _end(lit)
    # equality with a bare month or year means the column holds months or years (against full dates it would match
    # nothing, and an empty result never goes out); an unknown operator gets the benefit of the doubt
    if cut or op in ("?", "eq"):
        return _start(lit) - timedelta(days=1) if op == "lt" else _end(lit)
    # 'YYYY-MM-DD' sorts after 'YYYY-MM' (and 'YYYY'): against full dates the bound's own month or year is excluded
    return _start(lit) - timedelta(days=1)


def calendar_check(question: str, sql: str | None) -> dict:
    exp = expected_range(question or "")
    if exp is None or not sql:
        return {"verdict": "n/a", "kind": exp[2] if exp else None}
    lo, hi, kind = exp
    lits = _literals(sql)
    base = {"kind": kind, "expected": [lo.isoformat(), hi.isoformat()]}
    if not lits:
        return base | {"verdict": "unverifiable", "reason": "no date literals in the SQL"}
    if kind in ("month", "reiwa_month") and _MONTH_PART.search(sql):
        return base | {"verdict": "unverifiable", "reason": "the month is filtered as its own field"}
    cut = bool(_TRUNC.search(sql))
    starts = [_first_day(x, cut) for x in lits if x[4] in ("ge", "gt", "eq", "?")]
    ends = [_last_day(x, cut) for x in lits if x[4] in ("le", "lt", "eq", "?")]
    if not starts or not ends:
        return base | {"verdict": "mismatch", "reason": "open range (no " + ("start" if not starts else "end") + " bound)"}
    first, last = min(starts), max(ends)
    found = [first.isoformat(), last.isoformat()]
    if first != lo:
        return base | {"verdict": "mismatch", "found": found, "reason": "start date differs"}
    if last != hi:
        return base | {"verdict": "mismatch", "found": found, "reason": "end date differs"}
    return base | {"verdict": "ok", "found": found}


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
