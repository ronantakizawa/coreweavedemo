"""Shared setup for scripts: import path, .env, project names, JSONL helpers."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

ENTITY = os.environ.get("WANDB_ENTITY", "")          # your Forge team
PROJECT = os.environ.get("WANDB_PROJECT", "ja-text2sql")
WEAVE_PROJECT = f"{ENTITY}/{PROJECT}" if ENTITY else PROJECT
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return rows[:limit] if limit else rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def require_entity() -> None:
    """W&B Inference attributes usage to team/project and rejects a bare project name."""
    if not ENTITY:
        sys.exit("Set WANDB_ENTITY (your Forge team name) in .env before running this script.")
