"""Paired comparison of two evaluation result files on the same questions.

Inputs are the per-question records run_eval.py writes (results/<config>_t<trial>.jsonl), or their lenient copies
(results/lenient/, from rescore_lenient.py). Both systems answered the same questions, so the comparison is paired:
  - McNemar's exact test uses only the discordant questions, where exactly one system is right. If A and B were
    equally good, each of those would go to A or B like a fair coin, so the p-value comes from Binomial(k, 0.5),
    with k the number of discordant questions.
  - A paired bootstrap resamples questions (each keeps its A and B outcome) for a 95% interval on B - A.
  - Each accuracy gets a 95% Wilson interval.
Comparing two separate standard errors would ignore the pairing (PITFALLS.md, rule 13). The output also breaks the
accuracy down by question category and lists the failure types of the wrong answers. pipeline_coreweave.sh runs it
on the report's model pairs; build_report.py reads the paired_*.json files.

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
    """Print the paired comparison of A and B; with log, also save it as JSON and as a W&B run."""
    a = {r["id"]: r for r in read_jsonl(a_path)}
    b = {r["id"]: r for r in read_jsonl(b_path)}
    ids = sorted(set(a) & set(b))  # only questions both files answered: every test below needs pairs
    assert ids, "no shared question ids"
    ca, cb = [a[i]["correct"] for i in ids], [b[i]["correct"] for i in ids]  # aligned: index k is one question
    n = len(ids)
    for label, c in (("A", ca), ("B", cb)):
        lo, hi = wilson(sum(c), n)  # Wilson, not p ± 1.96 SE: it stays within 0-1 and works near 0% or 100%
        print(f"{label}: {sum(c)}/{n} = {sum(c) / n:.3f}  (95% CI {lo:.3f}-{hi:.3f})")
    m = mcnemar_exact(ca, cb)  # only_a / only_b: the discordant questions, the only ones the p-value uses
    lo, hi = bootstrap_diff(ca, cb)  # 5,000 resamples of the questions with a fixed seed, so reruns match
    print(f"B - A = {(sum(cb) - sum(ca)) / n:+.3f}  (paired bootstrap 95% CI {lo:+.3f} to {hi:+.3f})")
    print(f"McNemar exact: only A right {m['only_a']}, only B right {m['only_b']}, p = {m['p_value']:.4f}")
    # per category: [questions, A right, B right]; the category belongs to the question, so A's record has it
    cats = defaultdict(lambda: [0, 0, 0])
    for i in ids:
        cat = a[i]["category"]
        cats[cat][0] += 1
        cats[cat][1] += a[i]["correct"]
        cats[cat][2] += b[i]["correct"]
    print("\ncategory        n    A     B")
    for cat, (k, x, y) in sorted(cats.items()):
        print(f"{cat:14s} {k:3d}  {x / k:.2f}  {y / k:.2f}")
    # why the wrong answers were wrong (scorers.failure_type: sql_error, wrong_date_range, wrong_result, ...)
    fa = dict(Counter(a[i]["failure_type"] for i in ids if not a[i]["correct"]))
    fb = dict(Counter(b[i]["failure_type"] for i in ids if not b[i]["correct"]))
    print("\nfailure types A:", fa)
    print("failure types B:", fb)
    if log:
        na, nb = Path(a_path).stem, Path(b_path).stem  # file names without .jsonl, e.g. gpt-oss-120b-glossary-n3_t0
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
        # summary: the scalar results only (the dicts stay in the JSON and the table); the interval as two numbers
        run.summary.update({k: v for k, v in out.items() if isinstance(v, (int, float))} |
                           {"bootstrap_ci_low": lo, "bootstrap_ci_high": hi})
        run.log({"by_category": wandb.Table(columns=["category", "n", "acc_a", "acc_b"],
                                            data=[[c, k, x / k, y / k] for c, (k, x, y) in sorted(cats.items())])})
        run.finish()


if __name__ == "__main__":
    # A and B are positional; --log and --tag <name> may follow in any order
    rest = sys.argv[3:]
    main(sys.argv[1], sys.argv[2], "--log" in rest, rest[rest.index("--tag") + 1] if "--tag" in rest else "")
