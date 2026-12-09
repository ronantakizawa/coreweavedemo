"""Paired comparison of two evaluation result files on the same questions.

Usage: python scripts/compare.py results/A_t0.jsonl results/B_t0.jsonl [--log] [--tag lenient]
  --log  also logs a W&B run (job_type paired-test) and writes results/paired_<A>_vs_<B>.json
  --tag  a variant of the scoring (e.g. lenient, from rescore_lenient.py): writes results/<tag>/paired_... and
         names the run paired-<tag>-..., so it doesn't replace the strict comparison of the same files
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from _common import ENTITY, PROJECT, RESULTS, read_jsonl
from ja_sql.stats import bootstrap_diff, mcnemar_exact, wilson


def main(a_path: str, b_path: str, log: bool = False, tag: str = "") -> None:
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
    fa = dict(Counter(a[i]["failure_type"] for i in ids if not a[i]["correct"]))
    fb = dict(Counter(b[i]["failure_type"] for i in ids if not b[i]["correct"]))
    print("\nfailure types A:", fa)
    print("failure types B:", fb)
    if log:
        na, nb = Path(a_path).stem, Path(b_path).stem
        out = {"a": na, "b": nb, "n": n, "acc_a": sum(ca) / n, "acc_b": sum(cb) / n,
               "diff_b_minus_a": (sum(cb) - sum(ca)) / n, "bootstrap_ci": [lo, hi], "mcnemar_p": m["p_value"],
               "only_a_right": m["only_a"], "only_b_right": m["only_b"], "failure_types_a": fa, "failure_types_b": fb,
               "by_category": {c: {"n": k, "acc_a": x / k, "acc_b": y / k} for c, (k, x, y) in cats.items()}}
        out_dir = RESULTS / tag if tag else RESULTS
        out_dir.mkdir(exist_ok=True)
        (out_dir / f"paired_{na}_vs_{nb}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        import wandb
        run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="paired-test",
                         name=f"paired-{tag + '-' if tag else ''}{na}-vs-{nb}",
                         config={"a": na, "b": nb, "scoring": tag or "strict"})
        run.summary.update({k: v for k, v in out.items() if isinstance(v, (int, float))} |
                           {"bootstrap_ci_low": lo, "bootstrap_ci_high": hi})
        run.log({"by_category": wandb.Table(columns=["category", "n", "acc_a", "acc_b"],
                                            data=[[c, k, x / k, y / k] for c, (k, x, y) in sorted(cats.items())])})
        run.finish()


if __name__ == "__main__":
    rest = sys.argv[3:]
    main(sys.argv[1], sys.argv[2], "--log" in rest, rest[rest.index("--tag") + 1] if "--tag" in rest else "")
