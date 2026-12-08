"""Statistics for comparing systems on the same questions.

Lessons applied: report spread, not one number; compare paired outcomes with McNemar's exact test
(an earlier lab claimed significance from standard errors before running the paired test).
"""
import math
import random


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for an accuracy k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Two systems, same questions. b01 = only A right, b10 = only B right. Two-sided exact p-value."""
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
    """95% paired bootstrap interval for accuracy(B) - accuracy(A)."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] for i in idx) / n - sum(a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]
