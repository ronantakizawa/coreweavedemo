"""Statistics for comparing systems on the same questions.

Lessons applied: report spread, not one number; compare paired outcomes with McNemar's exact test
(an earlier lab claimed significance from standard errors before running the paired test).

run_eval.py logs a Wilson interval with each accuracy; compare.py and the report scripts compare two systems on the
same questions with mcnemar_exact and bootstrap_diff. Inputs are per-question booleans (correct or not).
"""
import math
import random


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for an accuracy k/n.

    Unlike the normal approximation p +/- z*sqrt(p(1-p)/n), it stays inside [0, 1] and holds up near 0% or 100%
    and for small n, where the accuracies here sit.
    """
    if n == 0:
        return 0.0, 0.0
    p = k / n
    # the Wilson score interval: a center pulled toward 1/2, and a half-width, both divided by 1 + z^2/n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Two systems, same questions. b01 = only A right, b10 = only B right. Two-sided exact p-value.

    Only the questions where the systems differ carry evidence. If neither system is better, each of those n
    questions is equally likely to go either way, so only_a follows Binomial(n, 1/2); the p-value doubles the tail
    P(X <= min(only_a, only_b)), capped at 1.
    """
    assert len(a) == len(b)
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p_value": 1.0}
    k = min(only_a, only_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"only_a": only_a, "only_b": only_b, "p_value": min(1.0, 2 * p)}


def bootstrap_diff(a: list[bool], b: list[bool], iters: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% paired bootstrap interval for accuracy(B) - accuracy(A).

    Resample the questions with replacement, the same draw for both systems (paired: a question that is hard for
    one is usually hard for the other, and the pairing keeps that), and take the 2.5th and 97.5th percentiles of the
    difference. Seeded, so the interval is reproducible.
    """
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]  # one resample of the question set
        diffs.append(sum(b[i] for i in idx) / n - sum(a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]
