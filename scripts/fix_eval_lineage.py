"""Repair the lineage of evaluation runs logged before 2026-12-09, when run_eval.py declared factory-eval as the input
of every evaluation, whatever its test set.

For each eval-* run whose test set isn't the factory test, this adds the dataset Artifact it actually read
(run_eval.SPLIT_ARTIFACTS: text2sql-tests-ja for the Spider/BIRD/manufacturing sets, factory-probe for the probe) and
notes the stale edge in the run's summary. The W&B API can add an input to a finished run but not remove one, so the
factory-eval edge stays on those runs; new runs declare only the right input. Also links sft-mix-v3.1 to the targeted
examples it was built from (extend_mix.py read them as a file).

Usage: python scripts/fix_eval_lineage.py [--dry-run]
"""
import argparse

import wandb

from _common import ENTITY, PROJECT
from run_eval import SPLIT_ARTIFACTS

NOTE = "lineage: also shows factory-eval as an input (a run_eval.py bug, fixed 2026-12-09); its test set is {}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    api = wandb.Api(timeout=120)
    fixed = 0
    for run in api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": {"$regex": "^eval-"}}):
        split = run.config.get("split", "factory_eval")
        want = SPLIT_ARTIFACTS.get(split)
        if split in ("factory_eval", "factory_traffic") or not want:
            continue
        have = {a.name.split(":")[0] for a in run.used_artifacts()}
        if want.split(":")[0] in have:
            continue
        print(f"{run.name}: + {want}")
        if not args.dry_run:
            run.use_artifact(api.artifact(f"{ENTITY}/{PROJECT}/{want}"))
            run.summary.update({"lineage_note": NOTE.format(want.split(":")[0])})
        fixed += 1
    mix_runs = list(api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": "sft-mix-v3.1"}))
    for run in mix_runs:
        if "sft-measure-v31" not in {a.name.split(":")[0] for a in run.used_artifacts()}:
            print(f"{run.name}: + sft-measure-v31:latest")
            if not args.dry_run:
                run.use_artifact(api.artifact(f"{ENTITY}/{PROJECT}/sft-measure-v31:latest"))
    print(f"{fixed} evaluation runs {'would get' if args.dry_run else 'got'} their test set as an input")


if __name__ == "__main__":
    main()
