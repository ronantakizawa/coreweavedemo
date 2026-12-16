"""Shared setup for scripts: import path, .env, project names, JSONL helpers.

The scripts in scripts/ (and those in app/) import it for its side effects as well as its names.
On import it puts src/ on sys.path, loads .env, points Weave's web links at Forge, and makes sure the results folder
exists. Its constants give every script the same W&B project (ENTITY, PROJECT, WEAVE_PROJECT) and the same
data/ and results/ folders, so one script's outputs are where the next one looks for them.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repo root (this file is scripts/_common.py)
sys.path.insert(0, str(ROOT / "src"))  # so `import ja_sql` works: the package lives in src/ and isn't pip-installed

# .env holds the W&B API key, entity and project (see .env.example). load_dotenv never overrides a variable that is
# already set, so the shell wins. python-dotenv is optional: without it, the variables must come from the shell.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

# Web links. The wandb SDK finds the Forge host from the API key, but Weave builds its links ("View Weave data at",
# call.ui_url) from WANDB_APP_URL and otherwise points them at wandb.ai. Forge serves the W&B app under /wandb.
# Traces themselves go to the shared Weave trace server either way; this only changes the links.
# setdefault: a WANDB_APP_URL set in the shell or in .env (loaded above) wins.
os.environ.setdefault("WANDB_APP_URL", "https://forge.coreweave.com/wandb")

ENTITY = os.environ.get("WANDB_ENTITY", "")          # your Forge team
PROJECT = os.environ.get("WANDB_PROJECT", "ja-text2sql")
# The name weave.init takes: entity/project, or the project alone (Weave then uses the API key's default entity)
WEAVE_PROJECT = f"{ENTITY}/{PROJECT}" if ENTITY else PROJECT
# The fine-tuned model's training run (CoreWeave Serverless SFT, Dec 10, 2026); its run ID is its name
TRAINING_RUN = "ja-sql-qwen38-27b"
DATA = ROOT / "data"  # the synthetic databases, question splits and training data (`make data`)
# JA_SQL_RESULTS keeps a side experiment (e.g. a local-model dry run) out of the demo's results/ folder.
# A relative path is taken from the repo root, not the current folder, so scripts work from anywhere.
# mkdir runs on import, one level only: the folder's parent must already exist.
_results = Path(os.environ.get("JA_SQL_RESULTS", "results"))
RESULTS = _results if _results.is_absolute() else ROOT / _results
RESULTS.mkdir(exist_ok=True)


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    """The rows of a JSON Lines file (one JSON object per line). limit keeps the first rows; None or 0 keeps all."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return rows[:limit] if limit else rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write one JSON object per line, replacing the file. ensure_ascii=False keeps Japanese text readable in the
    file instead of escaping it; default=str writes values JSON can't encode (paths, dates) as text."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def git_rev() -> str:
    """Short git revision of the repo, recorded in run configs (reproducibility)."""
    try:
        # --porcelain prints one line per modified or untracked file (git-ignored ones don't count): any line = dirty
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        return rev + ("-dirty" if dirty.strip() else "")
    except Exception:  # noqa: BLE001
        # not a git checkout (e.g. a downloaded archive), no commit yet, or no git installed
        return "uncommitted"


def require_entity() -> None:
    """W&B Inference attributes usage to team/project and rejects a bare project name.

    Scripts that address the W&B project by path (entity/project: runs, Artifacts, reports) call it first as well.
    sys.exit with a message prints it to stderr and ends the script with exit status 1."""
    if not ENTITY:
        sys.exit("Set WANDB_ENTITY (your Forge team name) in .env before running this script.")


def use_if_logged(run, name: str) -> None:
    """Record an Artifact as an input of run (lineage) if the project has it: name is "name:alias" in the run's
    project, or "entity/project/name:alias". The scripts read their files from disk, so the record is all an input
    adds. A project that never logged it (a new one, or another account's) gets a note instead of an error."""
    import wandb
    path = name if name.count("/") == 2 else f"{run.entity}/{run.project}/{name}"
    if wandb.Api(timeout=60).artifact_exists(path):
        run.use_artifact(path)
    else:
        print(f"note: no Artifact {path} to record as this run's input; lineage skipped")
