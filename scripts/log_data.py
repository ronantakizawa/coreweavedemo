"""Version the data as W&B Artifacts and publish the eval set as a Weave Dataset.

Artifacts (type "dataset"):
  factory-eval        factory.db + factory_eval.jsonl        (held out; never used for training)
  factory-traffic     factory.db + factory_traffic.jsonl     (simulated production questions)
  logistics-train     logistics.db + logistics_train/val.jsonl
  sft-gold            sft_gold.jsonl                         (ART expects exactly one .jsonl)

Where it sits: run it once per project, after `make data` (make_data.py writes the files). Later runs name these
Artifacts as their inputs, which is the lineage: run_eval.py (factory-eval), build_distill.py (logistics-train),
make_sft_v2.py (sft-gold), and train_sft_serverless.py trains on a dataset Artifact. W&B versions an Artifact by its
contents: logging files identical to the latest version adds no version.

Usage: python scripts/log_data.py
"""
import hashlib

import wandb
import weave

from _common import DATA, ENTITY, PROJECT, WEAVE_PROJECT, git_rev, read_jsonl, require_entity


def sha(path) -> str:
    """The first 16 hex digits of the file's SHA-256: a fingerprint in the metadata, to compare versions by eye."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main() -> None:
    """Log the four dataset Artifacts from one data-prep run, then publish factory_eval to Weave."""
    require_entity()
    # one run produces all four Artifacts; the config says which code generated them
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-prep",
                     config={"git": git_rev(), "generator": "src/ja_sql/questions.py"})
    # Artifact -> its files. Each question set ships with the database its questions run on, so it stands alone.
    specs = {
        "factory-eval": ["factory.db", "factory_eval.jsonl"],
        "factory-traffic": ["factory.db", "factory_traffic.jsonl"],
        "logistics-train": ["logistics.db", "logistics_train.jsonl", "logistics_val.jsonl"],
        "sft-gold": ["sft_gold.jsonl"],
    }
    for name, files in specs.items():
        # per file: its fingerprint, and the row count of a .jsonl
        meta = {f: {"sha256": sha(DATA / f)} for f in files}
        for f in files:
            if f.endswith(".jsonl"):
                meta[f]["rows"] = sum(1 for _ in open(DATA / f, encoding="utf-8"))
        art = wandb.Artifact(name, type="dataset", metadata=meta)
        for f in files:
            art.add_file(str(DATA / f))
        run.log_artifact(art)  # an output of this run
        print("logged artifact", name, meta)
    run.finish()

    # The eval set also as a versioned Weave Dataset, to browse it and to reference it from Weave
    weave.init(WEAVE_PROJECT)
    rows = read_jsonl(DATA / "factory_eval.jsonl")
    ref = weave.publish(weave.Dataset(name="factory_eval", rows=rows))
    print("published Weave dataset", ref.uri())


if __name__ == "__main__":
    main()
