"""A new version of a training mix: an existing mix Artifact plus extra examples read from a local file.

Lineage: only the base mix is recorded as the run's input Artifact. The extra examples are read from disk and only the
file's name goes into the run config, so this run doesn't link the new mix to their Artifact (sft-measure-v31 for
sft-mix-v3.1); fix_eval_lineage.py adds that input to the sft-mix-v3.1 run afterwards.

Where it sits: sft-mix-v3 comes from build_mix.py and the extra examples from make_measure_examples.py. The result,
sft-mix-v3.1 (data/sft_mix_v31.jsonl), is the mix train_sft_serverless.py trained the reported Qwen3.8-27B LoRA on.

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
    """Download the base mix, append the extra examples --repeat times, shuffle, write and log the result."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the mix Artifact to extend, e.g. sft-mix-v3:latest")
    ap.add_argument("--add", required=True, type=Path, help="extra examples (JSONL, same format)")
    ap.add_argument("--repeat", type=int, default=1, help="copies of the extra examples")
    ap.add_argument("--name", required=True, help="the new Artifact (and file) name")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    # the config records the base mix, the --add file's name and the repeat count
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-prep", name=args.name,
                     config={"base": args.base, "add": args.add.name, "repeat": args.repeat, "note": args.note})
    # the base mix is this run's input Artifact: the exact version the alias resolved to is recorded
    base_dir = Path(run.use_artifact(args.base).download())
    base = read_jsonl(next(base_dir.glob("*.jsonl")))  # a mix Artifact holds one .jsonl (ART's format)
    extra = read_jsonl(args.add)
    rows = base + extra * args.repeat  # repeated, so a few dozen examples carry weight among thousands
    random.Random(0).shuffle(rows)  # the trainer shuffles anyway; this keeps the file from ending in one block
    out = DATA / f"{args.name.replace('-', '_').replace('.', '')}.jsonl"  # sft-mix-v3.1 -> sft_mix_v31.jsonl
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
