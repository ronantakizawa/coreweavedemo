"""Log results/ as the next version of the W&B Artifact pipeline-results, the one `make results` downloads.

Run it after an analysis, so a fresh clone can rebuild every number of the report from exactly these files
(`make report`). results/report.md itself is left out: it's what the clone rebuilds.

Usage: python scripts/log_results.py [--note "after the v3.1 analysis"]
"""
import argparse

import wandb

from _common import ENTITY, PROJECT, RESULTS, git_rev, require_entity

# The other side of this upload: scripts/fetch_inputs.py downloads pipeline-results:latest into results/.
# The docstring above doubles as the --help text (description=__doc__).
SKIP = {"report.md"}  # matched by file name, in any subfolder


def main() -> None:
    # RawDescriptionHelpFormatter prints the docstring with its line breaks kept
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--note", default="")  # free text stored in the run's config and the version's metadata
    args = ap.parse_args()
    require_entity()
    # every file under results/, subfolders included (lenient/, gate/, logs/, ...), but not report.md or hidden
    # files such as .DS_Store
    files = sorted(p for p in RESULTS.rglob("*") if p.is_file() and p.name not in SKIP and not p.name.startswith("."))
    # A short run that only uploads. Its job type keeps it apart from evaluation and training runs in the project,
    # and its config records the code revision at upload time.
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="results-upload", name="pipeline-results",
                     config={"git": git_rev(), "source": "log_results.py", "note": args.note})
    # The same name every time, so each upload is the next version (v0, v1, ...) of one Artifact and :latest is the
    # newest. W&B versions by content: when the files and their paths are identical to the latest version's (same
    # digest), log_artifact makes no new version.
    art = wandb.Artifact("pipeline-results", type="results",
                         metadata={"files": len(files), "git": git_rev(), "note": args.note})
    for p in files:
        # name: the file's path inside the Artifact, relative to results/, so a download rebuilds the same tree
        art.add_file(str(p), name=str(p.relative_to(RESULTS)))
    # log_artifact uploads the files and records this run as the version's producer (its lineage);
    # finish() waits until the upload is done
    run.log_artifact(art)
    run.finish()
    print(f"logged {len(files)} files as pipeline-results")


if __name__ == "__main__":
    main()
