"""Version the data as W&B Artifacts and publish the eval set as a Weave Dataset.

Artifacts (type "dataset"):
  factory-eval        factory.db + factory_eval.jsonl        (held out; never used for training)
  factory-traffic     factory.db + factory_traffic.jsonl     (simulated production questions)
  logistics-train     logistics.db + logistics_train/val.jsonl
  sft-gold            sft_gold.jsonl                         (ART expects exactly one .jsonl)

Usage: python scripts/log_data.py
"""
import hashlib
import subprocess

import wandb
import weave

from _common import DATA, ENTITY, PROJECT, WEAVE_PROJECT, read_jsonl, require_entity


def sha(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "uncommitted"


def main() -> None:
    require_entity()
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-prep",
                     config={"git": git_rev(), "generator": "src/ja_sql/questions.py"})
    specs = {
        "factory-eval": ["factory.db", "factory_eval.jsonl"],
        "factory-traffic": ["factory.db", "factory_traffic.jsonl"],
        "logistics-train": ["logistics.db", "logistics_train.jsonl", "logistics_val.jsonl"],
        "sft-gold": ["sft_gold.jsonl"],
    }
    for name, files in specs.items():
        meta = {f: {"sha256": sha(DATA / f)} for f in files}
        for f in files:
            if f.endswith(".jsonl"):
                meta[f]["rows"] = sum(1 for _ in open(DATA / f, encoding="utf-8"))
        art = wandb.Artifact(name, type="dataset", metadata=meta)
        for f in files:
            art.add_file(str(DATA / f))
        run.log_artifact(art)
        print("logged artifact", name, meta)
    run.finish()

    weave.init(WEAVE_PROJECT)
    rows = read_jsonl(DATA / "factory_eval.jsonl")
    ref = weave.publish(weave.Dataset(name="factory_eval", rows=rows))
    print("published Weave dataset", ref.uri())


if __name__ == "__main__":
    main()
