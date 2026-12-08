"""Paired comparison of two evaluation result files on the same questions.

Usage: python scripts/compare.py results/qwen3.6-35b-a3b-glossary-n3_t0.jsonl results/trained-n3_t0.jsonl
"""
import sys
from collections import Counter, defaultdict

from _common import read_jsonl
from ja_sql.stats import bootstrap_diff, mcnemar_exact, wilson


def main(a_path: str, b_path: str) -> None:
    a = {r["id"]: r for r in read_jsonl(a_path)}
    b = {r["id"]: r for r in read_jsonl(b_path)}
    ids = sorted(set(a) & set(b))
    assert ids, "no shared question ids"
    ca, cb = [a[i]["correct"] for i in ids], [b[i]["correct"] for i in ids]
    n = len(ids)
    for label, c in (("A", ca), ("B", cb)):
        lo, hi = wilson(sum(c), n)
        print(f"{label}: {sum(c)}/{n} = {sum(c) / n:.3f}  (95% CI {lo:.3f}-{hi:.3f})")
    m = mcnemar_exact(ca, cb)
    lo, hi = bootstrap_diff(ca, cb)
    print(f"B - A = {(sum(cb) - sum(ca)) / n:+.3f}  (paired bootstrap 95% CI {lo:+.3f} to {hi:+.3f})")
    print(f"McNemar exact: only A right {m['only_a']}, only B right {m['only_b']}, p = {m['p_value']:.4f}")
    cats = defaultdict(lambda: [0, 0, 0])
    for i in ids:
        cat = a[i]["category"]
        cats[cat][0] += 1
        cats[cat][1] += a[i]["correct"]
        cats[cat][2] += b[i]["correct"]
    print("\ncategory        n    A     B")
    for cat, (k, x, y) in sorted(cats.items()):
        print(f"{cat:14s} {k:3d}  {x / k:.2f}  {y / k:.2f}")
    print("\nfailure types A:", dict(Counter(a[i]["failure_type"] for i in ids if not a[i]["correct"])))
    print("failure types B:", dict(Counter(b[i]["failure_type"] for i in ids if not b[i]["correct"])))


if __name__ == "__main__":
    main(*sys.argv[1:3])
