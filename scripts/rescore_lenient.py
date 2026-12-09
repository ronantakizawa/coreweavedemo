"""Re-score evaluation results with a reader's notion of correct: the answer's result contains the gold result.

Strict execution accuracy (run_eval.py; Spider and BIRD score the same way) marks an answer wrong when it returns
extra columns, e.g. "SELECT Year, COUNT(*) ... LIMIT 1" for "which year had the most concerts?" against a gold
"SELECT Year". A person reading the answer gets the year either way, and a fine-tuned model learns the benchmark's
answer format, which inflates its lead over a general model. Here an answer also counts as correct when some of its
columns, in some order, reproduce the gold result exactly: the same rows, in the same order when the gold query
orders them. Strictly correct answers stay correct; answers without SQL stay wrong.

Writes results/lenient/<name>.jsonl (each record's "correct" re-scored, "correct_strict" kept), so business_report.py
and cascade_report.py run on them unchanged, and results/lenient/summary.json; prints strict vs lenient accuracy.

Usage (the test databases copied from the VM, where the result files point to /home/demo/v3db):
  python scripts/rescore_lenient.py results/*-n3-manufacturing_ja_t0.jsonl ... --db-root <copy of ~/v3db> [--log]
"""
import argparse
import json
import multiprocessing as mp
from collections import Counter
from itertools import product
from pathlib import Path

from _common import DATA, ENTITY, PROJECT, RESULTS, read_jsonl
from ja_sql.agent import db_path
from ja_sql.sqlcheck import _norm, run_sql

VM_ROOT = "/home/demo/v3db"
MAX_COMBOS = 5000


def contains(gold: list, pred: list, ordered: bool) -> bool:
    """True when some columns of pred, in some order, equal gold (same rows; same order if ordered)."""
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
        if n >= MAX_COMBOS:
            break
        if len(set(combo)) < k:
            continue
        proj = [tuple(r[c] for c in combo) for r in p]
        if (proj == g) if ordered else (Counter(proj) == Counter(g)):
            return True
    return False


def rescore(job: tuple) -> bool:
    rec, item, root = job
    if rec["correct"]:
        return True
    if not rec.get("sql"):
        return False
    db = item["db"]
    path = db.replace(VM_ROOT, root, 1) if db.startswith(VM_ROOT) else db_path(db)
    gold, _, gerr = run_sql(path, item["gold_sql"])
    pred, _, perr = run_sql(path, rec["sql"])
    return gerr is None and perr is None and contains(gold, pred, item["ordered"])


def split_of(stem: str) -> str:
    for s in ("manufacturing_ja", "spider_dev_ja", "bird_dev_ja"):
        if stem.rsplit("_t", 1)[0].endswith("-" + s):
            return s
    return "factory_eval"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--db-root", required=True, help="local copy of the VM's ~/v3db (test databases)")
    ap.add_argument("--log", action="store_true", help="log the summary table to W&B (run lenient-rescore)")
    args = ap.parse_args()
    out_dir = RESULTS / "lenient"
    out_dir.mkdir(exist_ok=True)
    summary = []
    with mp.Pool() as pool:
        for f in args.files:
            split = split_of(f.stem)
            items = {r["id"]: r for r in read_jsonl(DATA / f"{split}.jsonl")}
            recs = read_jsonl(f)
            ok = pool.map(rescore, [(r, items[r["id"]], args.db_root) for r in recs], chunksize=8)
            new = [r | {"correct": bool(c), "correct_strict": r["correct"],
                        "failure_type": r["failure_type"] if r["correct"] or not c else "extra_columns"}
                   for r, c in zip(recs, ok)]
            (out_dir / f.name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new))
            row = {"file": f.stem, "split": split, "n": len(recs),
                   "strict": sum(r["correct"] for r in recs) / len(recs), "lenient": sum(ok) / len(recs)}
            summary.append(row)
            print(f"{f.stem:62s} n={row['n']:5d}  strict {row['strict']:.3f}  lenient {row['lenient']:.3f}  "
                  f"(+{(row['lenient'] - row['strict']) * 100:.1f})")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    if args.log:
        import wandb
        run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="analysis", name="lenient-rescore",
                         config={"rule": "correct if some columns of the answer reproduce the gold result exactly"})
        run.log({"strict_vs_lenient": wandb.Table(columns=list(summary[0]), data=[list(r.values()) for r in summary])})
        art = wandb.Artifact("lenient-rescore", type="results", metadata={"files": len(summary)})
        art.add_dir(str(out_dir))
        run.log_artifact(art)
        run.finish()


if __name__ == "__main__":
    main()
