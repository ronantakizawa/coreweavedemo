"""Re-score evaluation results with a reader's notion of correct: the answer's result contains the gold result.

Strict execution accuracy (run_eval.py; Spider and BIRD score the same way) marks an answer wrong when it returns
extra columns, e.g. "SELECT Year, COUNT(*) ... LIMIT 1" for "which year had the most concerts?" against a gold
"SELECT Year". A person reading the answer gets the year either way, and a fine-tuned model learns the benchmark's
answer format, which inflates its lead over a general model. Here an answer also counts as correct when some of its
columns, in some order, reproduce the gold result exactly: the same rows, in the same order when the gold query
orders them. Strictly correct answers stay correct; answers without SQL stay wrong.

Writes results/lenient/<name>.jsonl (each record's "correct" re-scored, "correct_strict" kept), so compare.py and
the business measures run on them unchanged, and results/lenient/summary.json; prints strict vs lenient accuracy.

pipeline_coreweave.sh runs it (step 4) on the unseen-database results. compare.py --tag lenient and the W&B
Report's unseen-database numbers read results/lenient/. Each re-scored answer runs two queries (gold and
answer) on databases that can be slow, so the records are re-scored in a pool of worker processes.

Usage (the test databases from `make test-dbs`; the test sets point to /home/demo/v3db, where they were built):
  python scripts/rescore_lenient.py results/*-n3-manufacturing_ja_t0.jsonl ... --db-root ~/v3db [--log]
"""
import argparse
import json
import multiprocessing as mp
import re
from pathlib import Path

from _common import DATA, ENTITY, PROJECT, RESULTS, read_jsonl
from ja_sql.agent import db_path
from ja_sql.sqlcheck import result_contains, run_sql

# where the test databases were on the machine that built the test sets: build_mix.py stored absolute paths
BUILD_ROOT = "/home/demo/v3db"


contains = result_contains  # (kept under its old name)


def rescore(job: tuple) -> bool:
    """Is this answer correct under the lenient rule? Runs in a worker process, so it takes one tuple:
    (the result record, its test item with the gold SQL and database, the local copy of those databases)."""
    rec, item, root = job
    if rec["correct"]:
        return True
    if not rec.get("sql"):
        return False
    db = item["db"]
    # a build-machine path is moved under the local copy; a factory name resolves under data/ (agent.db_path)
    path = db.replace(BUILD_ROOT, root, 1) if db.startswith(BUILD_ROOT) else db_path(db)
    gold, _, gerr = run_sql(path, item["gold_sql"])
    pred, _, perr = run_sql(path, rec["sql"])
    # a query that fails or times out, gold or answer, never counts; ordered: the gold result's row order matters
    return gerr is None and perr is None and contains(gold, pred, item["ordered"])


def split_of(stem: str) -> str:
    """The test set of a result file: <config>-n<k>-<split>_t<trial>; the factory test has no split suffix. Any test
    set under data/ works (a fixed list sent bird_dev_ja_flagged to the factory test)."""
    # drop _t<trial>, then take what follows -n<k>-; \w has no '-', so the split is the whole last part
    m = re.search(r"-n\d+-(\w+)$", stem.rsplit("_t", 1)[0])
    return m.group(1) if m and (DATA / f"{m.group(1)}.jsonl").exists() else "factory_eval"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--db-root", required=True, help="local copy of the test databases (make test-dbs writes ~/v3db)")
    ap.add_argument("--log", action="store_true", help="log the summary table to W&B (run lenient-rescore)")
    args = ap.parse_args()
    out_dir = RESULTS / "lenient"
    out_dir.mkdir(exist_ok=True)
    summary = []
    with mp.Pool() as pool:  # one worker per CPU core
        for f in args.files:
            split = split_of(f.stem)
            # the test items hold what the records don't: the gold SQL, the database and whether order matters
            items = {r["id"]: r for r in read_jsonl(DATA / f"{split}.jsonl")}
            recs = read_jsonl(f)
            ok = pool.map(rescore, [(r, items[r["id"]], args.db_root) for r in recs], chunksize=8)
            # the strict verdict stays next to the lenient one; an answer only the lenient rule accepts is labelled
            # extra_columns (its result holds the gold result plus more)
            new = [r | {"correct": bool(c), "correct_strict": r["correct"],
                        "failure_type": r["failure_type"] if r["correct"] or not c else "extra_columns"}
                   for r, c in zip(recs, ok)]
            (out_dir / f.name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new))
            # strict: the scores as logged; lenient: the same answers under the containment rule
            row = {"file": f.stem, "split": split, "n": len(recs),
                   "strict": sum(r["correct"] for r in recs) / len(recs), "lenient": sum(ok) / len(recs)}
            summary.append(row)
            print(f"{f.stem:62s} n={row['n']:5d}  strict {row['strict']:.3f}  lenient {row['lenient']:.3f}  "
                  f"(+{(row['lenient'] - row['strict']) * 100:.1f})")
    # merge with earlier runs of this script: one row per result file, the newest score wins
    path = out_dir / "summary.json"
    old = json.loads(path.read_text()) if path.exists() else []
    seen = {r["file"] for r in summary}
    summary = [r for r in old if r["file"] not in seen] + summary
    path.write_text(json.dumps(summary, indent=1))
    if args.log:  # the strict-vs-lenient table, and the whole results/lenient/ folder as an Artifact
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
