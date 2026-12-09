"""Run SQL read-only with a timeout, and compare result sets (execution accuracy)."""
import math
import sqlite3
import time
from collections import Counter

TIMEOUT_S = 10.0
MAX_ROWS = 200


def _deny_writes(action, *_):
    # Allow reads and functions only; anything else (INSERT, ATTACH, PRAGMA writes...) is denied.
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def run_sql(db_path: str, sql: str):
    """Return (rows, columns, error). Opens the file read-only, denies non-read actions, times out."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.set_authorizer(_deny_writes)
    deadline = time.monotonic() + TIMEOUT_S
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        cols = [c[0] for c in (cur.description or [])]
        return rows[:MAX_ROWS], cols, None
    except Exception as e:  # noqa: BLE001 - any SQL error is a failed attempt
        return None, [], f"{type(e).__name__}: {e}"[:300]
    finally:
        con.close()


def _norm(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else round(v, 4)
    if isinstance(v, bytes):
        return v.hex()
    return v


def same_result(gold_rows, pred_rows, ordered: bool) -> bool:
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
    if gw == pw and gw <= 4:
        from itertools import permutations
        for perm in permutations(range(pw)):
            if same_result(gold_rows, [tuple(r[i] for i in perm) for r in pred_rows], ordered):
                return True
    if category == "topk" and pw == 1:
        return same_result([(r[0],) for r in gold_rows], pred_rows, ordered)
    return False


def result_contains(gold, pred, ordered: bool) -> bool:
    """True when some columns of pred, in some order, reproduce gold exactly: the same rows (in the same order when
    ordered). An answer with extra columns (the year and its count, for "which year?") still holds the answer."""
    from itertools import product
    if not gold or not pred or len(gold) != len(pred) or len(pred[0]) < len(gold[0]):
        return False
    g = [tuple(_norm(v) for v in r) for r in gold]
    p = [tuple(_norm(v) for v in r) for r in pred]
    k, j = len(g[0]), len(p[0])
    gcols = [Counter(r[c] for r in g) for c in range(k)]
    pcols = [Counter(r[c] for r in p) for c in range(j)]
    cands = [[pc for pc in range(j) if pcols[pc] == gcols[gc]] for gc in range(k)]
    if not all(cands):
        return False
    for n, combo in enumerate(product(*cands)):
        if n >= 5000:  # many identical columns: give up rather than enumerate
            break
        if len(set(combo)) < k:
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
    return same_result_lenient(a, b, False)


def nontrivial(rows) -> bool:
    """A result is informative if it has at least one non-NULL value."""
    return bool(rows) and any(v is not None for r in rows for v in r)
