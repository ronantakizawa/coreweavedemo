"""A new version of a training mix: an existing mix Artifact plus extra examples, logged with lineage to both.

Usage: python scripts/extend_mix.py --base sft-mix-v3:latest --add data/sft_measure_v31.jsonl --repeat 5 \
           --name sft-mix-v3.1 --note "measure-vs-phrasing examples (make_measure_examples.py)"
"""
import argparse
import json
import random
from pathlib import Path

import wandb

from _common import DATA, ENTITY, PROJECT, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the mix Artifact to extend, e.g. sft-mix-v3:latest")
    ap.add_argument("--add", required=True, type=Path, help="extra examples (JSONL, same format)")
    ap.add_argument("--repeat", type=int, default=1, help="copies of the extra examples")
    ap.add_argument("--name", required=True, help="the new Artifact (and file) name")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-prep", name=args.name,
                     config={"base": args.base, "add": args.add.name, "repeat": args.repeat, "note": args.note})
    base_dir = Path(run.use_artifact(args.base).download())
    base = read_jsonl(next(base_dir.glob("*.jsonl")))
    extra = read_jsonl(args.add)
    rows = base + extra * args.repeat
    random.Random(0).shuffle(rows)  # the trainer shuffles anyway; this keeps the file from ending in one block
    out = DATA / f"{args.name.replace('-', '_').replace('.', '')}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    meta = {"base": args.base, "base_examples": len(base), "added": len(extra), "repeat": args.repeat,
            "train_examples": len(rows), "note": args.note}
    art = wandb.Artifact(args.name, type="dataset", metadata=meta,
                         description=f"{args.base} plus {len(extra)} examples x{args.repeat} ({args.note})")
    art.add_file(str(out))
    run.log_artifact(art)
    run.summary.update(meta)
    run.finish()
    print(json.dumps(meta, ensure_ascii=False), "->", out)


if __name__ == "__main__":
    main()
