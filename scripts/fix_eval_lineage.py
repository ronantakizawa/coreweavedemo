"""Repair the lineage of evaluation runs logged before 2026-12-09, when run_eval.py declared factory-eval as the input
of every evaluation, whatever its test set.

For each eval-* run whose test set is neither the factory test nor factory_traffic, this adds the dataset Artifact it
actually read (run_eval.SPLIT_ARTIFACTS: text2sql-tests-ja for the Spider/BIRD/manufacturing sets, factory-probe for
the probe, bird-dev-ja-flagged for the flagged BIRD dev questions) and notes the stale edge in the run's summary.
The W&B API can add an input to a finished run but not remove one, so the factory-eval edge stays on those runs; new
runs declare only the right input. Also links sft-mix-v3.1 to the targeted examples it was built from (extend_mix.py
read them as a file).

Lineage is the graph W&B draws from each run's input and output Artifacts: it answers "which data produced this
number?". A one-off repair; running it again is safe, because a run that already lists its test set is skipped.

Usage: python scripts/fix_eval_lineage.py [--dry-run]
"""
import argparse

import wandb

from _common import ENTITY, PROJECT
from run_eval import SPLIT_ARTIFACTS

# Written to each repaired run's summary, so whoever opens the run sees why factory-eval is still listed as an input
NOTE = "lineage: also shows factory-eval as an input (a run_eval.py bug, fixed 2026-12-09); its test set is {}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    api = wandb.Api(timeout=120)  # the public API: reads runs, and edits them after they finished
    fixed = 0
    # every evaluation run (run_eval.py names them eval-<config>-t<trial>): a MongoDB-style regex filter on the name
    for run in api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": {"$regex": "^eval-"}}):
        split = run.config.get("split", "factory_eval")  # no split recorded: run_eval.py's default
        want = SPLIT_ARTIFACTS.get(split)  # the dataset Artifact this test set was logged as
        # Skip the factory runs, test sets without a dataset Artifact, and runs that already list the right input
        # (so running the script again changes nothing).
        if split in ("factory_eval", "factory_traffic") or not want:
            continue
        have = {a.name.split(":")[0] for a in run.used_artifacts()}  # input Artifacts by name, version dropped
        if want.split(":")[0] in have:
            continue
        print(f"{run.name}: + {want}")
        if not args.dry_run:
            run.use_artifact(api.artifact(f"{ENTITY}/{PROJECT}/{want}"))  # adds the input edge to the finished run
            run.summary.update({"lineage_note": NOTE.format(want.split(":")[0])})
        fixed += 1
    # The training-data run: extend_mix.py read the targeted examples from disk, so the run never declared them.
    mix_runs = list(api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": "sft-mix-v3.1"}))
    for run in mix_runs:
        if "sft-measure-v31" not in {a.name.split(":")[0] for a in run.used_artifacts()}:
            print(f"{run.name}: + sft-measure-v31:latest")
            if not args.dry_run:
                run.use_artifact(api.artifact(f"{ENTITY}/{PROJECT}/sft-measure-v31:latest"))
    print(f"{fixed} evaluation runs {'would get' if args.dry_run else 'got'} their test set as an input")


if __name__ == "__main__":
    main()
