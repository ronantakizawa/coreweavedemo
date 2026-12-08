"""Shared setup for scripts: import path, .env, project names, JSONL helpers."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

# Web links. The wandb SDK finds the Forge host from the API key, but Weave builds its links ("View Weave data at",
# call.ui_url) from WANDB_APP_URL and otherwise points them at wandb.ai. Forge serves the W&B app under /wandb.
# Traces themselves go to the shared Weave trace server either way; this only changes the links.
os.environ.setdefault("WANDB_APP_URL", "https://forge.coreweave.com/wandb")

ENTITY = os.environ.get("WANDB_ENTITY", "")          # your Forge team
PROJECT = os.environ.get("WANDB_PROJECT", "ja-text2sql")
WEAVE_PROJECT = f"{ENTITY}/{PROJECT}" if ENTITY else PROJECT
DATA = ROOT / "data"
# JA_SQL_RESULTS keeps a side experiment (e.g. a local-model dry run) out of the demo's results/ folder.
_results = Path(os.environ.get("JA_SQL_RESULTS", "results"))
RESULTS = _results if _results.is_absolute() else ROOT / _results
RESULTS.mkdir(exist_ok=True)


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return rows[:limit] if limit else rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def git_rev() -> str:
    """Short git revision of the repo, recorded in run configs (reproducibility)."""
    try:
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        return rev + ("-dirty" if dirty.strip() else "")
    except Exception:  # noqa: BLE001
        return "uncommitted"


def require_entity() -> None:
    """W&B Inference attributes usage to team/project and rejects a bare project name."""
    if not ENTITY:
        sys.exit("Set WANDB_ENTITY (your Forge team name) in .env before running this script.")
