"""Run SQL read-only with a timeout, and compare result sets (execution accuracy).

The model writes the SQL, so run_sql treats it as untrusted, with three layers: the file opens read-only, an
authorizer denies every action except reading, and a progress handler stops a query after TIMEOUT_S. The comparisons
define "the same answer" for the whole project: the scorers (correct or not), the vote (which samples agree) and the
cross-model gate (do two models agree) all use them.
"""
import math
import sqlite3
import time
from collections import Counter

TIMEOUT_S = 10.0  # seconds of wall time per query
MAX_ROWS = 200  # rows kept per result (the model sees at most 20 of them: agent.execute_tool)


def _deny_writes(action, *_):
    # Allow reads and functions only; anything else (INSERT, ATTACH, PRAGMA writes...) is denied.
    # SQLite calls this while it compiles a statement, once per action; a denial fails the statement with "not
    # authorized" before it runs. WITH RECURSIVE is its own action, so recursive CTEs are denied too.
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def run_sql(db_path: str, sql: str):
    """Return (rows, columns, error). Opens the file read-only, denies non-read actions, times out."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)  # a URI with mode=ro: SQLite itself refuses writes
    con.set_authorizer(_deny_writes)
    deadline = time.monotonic() + TIMEOUT_S
    # SQLite calls the handler every 10,000 virtual-machine steps; a non-zero return interrupts the query
    # (OperationalError: interrupted), which comes back as an error below.
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        cols = [c[0] for c in (cur.description or [])]  # column names; description is None without a result
        return rows[:MAX_ROWS], cols, None  # a longer result is cut at MAX_ROWS rows, with no flag
    except Exception as e:  # noqa: BLE001 - any SQL error is a failed attempt
        # the message goes back to the model as the tool result, cut short to keep its context small
        return None, [], f"{type(e).__name__}: {e}"[:300]
    finally:
        con.close()


def _norm(v):
    """A value as compared: a float rounded to 4 decimals (so float noise, such as a different summation order, doesn't
    break a match; 0.0312 and 0.031204 compare equal), NaN as a string (NaN never equals itself), bytes as hex."""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else round(v, 4)
    if isinstance(v, bytes):
        return v.hex()
    return v


def same_result(gold_rows, pred_rows, ordered: bool) -> bool:
    """Strict execution match: the same rows with the same columns in the same order. Row order counts only when
    ordered (top-k); otherwise the rows compare as a multiset (Counter, so duplicates count). An int equals the same
    float (1 == 1.0, with the same hash), so SUM over integers matches a float answer of the same value."""
    if pred_rows is None:
        return False
    g = [tuple(_norm(v) for v in r) for r in gold_rows]
    p = [tuple(_norm(v) for v in r) for r in pred_rows]
    return g == p if ordered else Counter(g) == Counter(p)


def same_result_lenient(gold_rows, pred_rows, ordered: bool, category: str = "") -> bool:
    """Execution match that ignores column order, and accepts a top-k answer with only the names.

    Without this, a correct query that selects the same columns in a different order, or lists the
    top 3 names without their totals, would be scored wrong.
    """
    if same_result(gold_rows, pred_rows, ordered):
        return True
    if not pred_rows or not gold_rows:
        return False
    gw, pw = len(gold_rows[0]), len(pred_rows[0])
    if gw == pw and gw <= 4:  # each column order, up to 4 columns (4! = 24 tries); wider results compare as is
        from itertools import permutations
        for perm in permutations(range(pw)):
            if same_result(gold_rows, [tuple(r[i] for i in perm) for r in pred_rows], ordered):
                return True
    if category == "topk" and pw == 1:  # names only: compare with the gold's first column, the names
        return same_result([(r[0],) for r in gold_rows], pred_rows, ordered)
    return False


def result_contains(gold, pred, ordered: bool) -> bool:
    """True when some columns of pred, in some order, reproduce gold exactly: the same rows (in the same order when
    ordered). An answer with extra columns (the year and its count, for "which year?") still holds the answer.

    The lenient score for the real-world sets (Spider, BIRD): scripts/rescore_lenient.py. Not used by the vote or
    the cross-model gate, which need the same rows (results_agree).
    """
    from itertools import product
    if not gold or not pred or len(gold) != len(pred) or len(pred[0]) < len(gold[0]):
        return False
    g = [tuple(_norm(v) for v in r) for r in gold]
    p = [tuple(_norm(v) for v in r) for r in pred]
    k, j = len(g[0]), len(p[0])
    # each column's multiset of values: a pred column can stand for a gold column only if they hold the same values
    gcols = [Counter(r[c] for r in g) for c in range(k)]
    pcols = [Counter(r[c] for r in p) for c in range(j)]
    cands = [[pc for pc in range(j) if pcols[pc] == gcols[gc]] for gc in range(k)]  # candidates per gold column
    if not all(cands):
        return False
    # try each choice of one candidate per gold column, then check the rows line up
    for n, combo in enumerate(product(*cands)):
        if n >= 5000:  # many identical columns: give up rather than enumerate
            break
        if len(set(combo)) < k:  # two gold columns can't share one pred column
            continue
        proj = [tuple(r[c] for c in combo) for r in p]
        if (proj == g) if ordered else (Counter(proj) == Counter(g)):
            return True
    return False


def results_agree(a, b) -> bool:
    """Two answers' results agree: the same rows, in any column and row order. Used for the cross-model safety gate,
    so it is deliberately strict: an answer that only shares some columns with the other doesn't count (allowing
    that let 8.9% wrong answers through on the manufacturing test, against 5.2% for the same rows). Empty or missing
    results never agree."""
    if not nontrivial(a) or not nontrivial(b):
        return False
    return same_result_lenient(a, b, False)  # row order ignored, even for top-k


def nontrivial(rows) -> bool:
    """A result is informative if it has at least one non-NULL value."""
    return bool(rows) and any(v is not None for r in rows for v in r)
