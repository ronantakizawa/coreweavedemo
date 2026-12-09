"""Log results/ as the next version of the W&B Artifact pipeline-results, the one `make results` downloads.

Run it after an analysis, so a fresh clone can rebuild every number of the report from exactly these files
(`make report`). results/report.md itself is left out: it's what the clone rebuilds.

Usage: python scripts/log_results.py [--note "after the v3.1 analysis"]
"""
import argparse

import wandb

from _common import ENTITY, PROJECT, RESULTS, git_rev, require_entity

SKIP = {"report.md"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    require_entity()
    files = sorted(p for p in RESULTS.rglob("*") if p.is_file() and p.name not in SKIP and not p.name.startswith("."))
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="results-upload", name="pipeline-results",
                     config={"git": git_rev(), "source": "log_results.py", "note": args.note})
    art = wandb.Artifact("pipeline-results", type="results",
                         metadata={"files": len(files), "git": git_rev(), "note": args.note})
    for p in files:
        art.add_file(str(p), name=str(p.relative_to(RESULTS)))
    run.log_artifact(art)
    run.finish()
    print(f"logged {len(files)} files as pipeline-results")


if __name__ == "__main__":
    main()
