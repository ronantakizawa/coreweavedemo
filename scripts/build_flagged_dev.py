"""The 46 flagged BIRD dev questions as a test set, built exactly like bird_dev_ja (build_mix.py): the same
translations, the same English evidence hint appended as 「（参考: …）」, and the same gold-SQL checks (it must run,
return a non-trivial result and take under 5 s). Only the selection differs: the rows whose translation is flagged,
where bird_dev_ja takes the clean ones. Evaluating both gives execution accuracy on clean vs flagged questions, the
split the BIRD-SQL-Japanese card recommends. flagged_dev_report.py compares the two, per model and per difficulty.

Usage (where the test databases are):
  python scripts/build_flagged_dev.py --bird-ja results/translate --bird-dev-json ~/v3src/dev.json \
      --bird-dev-db ~/v3db/bird/validation/dev_databases [--log]
  python scripts/build_flagged_dev.py --log     # log the existing file only
  python scripts/run_eval.py --models ... --glossary --split bird_dev_ja_flagged
Writes data/bird_dev_ja_flagged.jsonl and prints how many were kept, or dropped and why. --log versions it as the
W&B Artifact bird-dev-ja-flagged, which run_eval.py records as each evaluation's input (lineage).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from _common import DATA, ENTITY, PROJECT, git_rev
from build_mix import build, with_hint

OUT = DATA / "bird_dev_ja_flagged.jsonl"


def log_artifact() -> None:
    """Version data/bird_dev_ja_flagged.jsonl as the W&B Artifact bird-dev-ja-flagged (one question per line)."""
    import wandb
    n = sum(1 for _ in OUT.open())
    # the with block finishes the run; the git revision in the config ties the file to the code that built it
    with wandb.init(entity=ENTITY or None, project=PROJECT, job_type="build-flagged-dev", name="build-flagged-dev",
                    config={"git": git_rev()}) as run:
        art = wandb.Artifact("bird-dev-ja-flagged", type="dataset", metadata={"questions": n},
                             description="BIRD-SQL-Japanese dev questions whose translation is flagged, built like "
                                         "bird_dev_ja (evidence hint, gold SQL that runs in under 5 s)")
        art.add_file(str(OUT))
        run.log_artifact(art)
    print(f"logged bird-dev-ja-flagged ({n} questions)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bird-ja", type=Path, help="folder with bird_dev.qingqiu.jsonl")
    ap.add_argument("--bird-dev-json", type=Path, help="BIRD's dev.json")
    ap.add_argument("--bird-dev-db", type=Path, help="BIRD's dev_databases folder")
    ap.add_argument("--log", action="store_true", help="log the file as the W&B Artifact bird-dev-ja-flagged")
    a = ap.parse_args()
    inputs = (a.bird_ja, a.bird_dev_json, a.bird_dev_db)
    if any(inputs) and not all(inputs):
        ap.error("--bird-ja, --bird-dev-json and --bird-dev-db go together")
    if all(inputs):
        build_split(a)
    elif not a.log:
        ap.error("give the three build inputs, or --log to log the existing file")
    if a.log:
        log_artifact()


def build_split(a: argparse.Namespace) -> None:
    """Select the flagged rows of the BIRD dev translation and pass each through build_mix.build, the checks every
    bird_dev_ja question passed; write the ones that pass."""
    dev = json.loads(a.bird_dev_json.read_text())  # BIRD's own dev file: the difficulty of each question
    items = []
    for line in (a.bird_ja / "bird_dev.qingqiu.jsonl").read_text().splitlines():  # the winning model's translations
        r = json.loads(line)
        if not r["flags"]:  # a clean translation belongs to bird_dev_ja
            continue
        src = dev[int(r["id"].rsplit("-", 1)[1])]  # bird-dev-<index in dev.json>
        assert src["question"] == r["question"], f"{r['id']} does not match dev.json"
        # kind "test": build() returns a test item, not a training conversation. The category is BIRD's difficulty
        # (simple, moderate, challenging), so flagged_dev_report.py can compare at equal difficulty.
        items.append({"kind": "test", "split": "bird_dev_ja_flagged", "category": src["difficulty"],
                      "db_id": r["db_id"], "path": str(a.bird_dev_db / r["db_id"] / f"{r['db_id']}.sqlite"),
                      "question": with_hint(r["ja"], r["evidence"]), "sql": r["sql"], "id": r["id"]})
    stats, tests = Counter(), []
    for it in items:
        res = build(it)
        # kept, or why not: no database, gold SQL error, timeout, empty or trivial result, gold slower than 5 s
        stats["kept" if res["ok"] else res["reason"]] += 1
        if res["ok"]:
            tests.append(res["test"])
    OUT.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tests))
    print(f"{len(items)} flagged dev questions: {dict(stats)} -> data/bird_dev_ja_flagged.jsonl")


if __name__ == "__main__":
    main()
