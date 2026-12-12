"""Fetch what a fresh clone needs: W&B Artifacts (the exact versions used) and the public Spider databases.

  results      the logged results, so every number in the W&B Report can be rebuilt on a laptop, no GPU:
                 pipeline-results  -> results/          (evaluations, paired tests, cascades, serving, telemetry)
                 lenient-rescore   -> results/lenient/  (re-scored real-database results)
                 gate-report       -> results/gate/     (the safety-gate replay)
                 text2sql-tests-ja -> data/             (the v3 test sets)
               then `python scripts/build_report.py --offline` writes results/report.md (make results report).
  v3-sources   the inputs of the v3 training mix, as pipeline_v3.sh expects them (it runs this itself when they
               are missing):
                 text2sql-sources  -> <dest>/train_ja.json, dev_ja.json (MultiSpider), dev.json (BIRD dev)
                 bird-ja           -> results/translate/bird_{train,dev}.qingqiu.jsonl (our translation)
                 Spider databases  -> <dest>/spider_data.zip (official Google Drive zip, 206 MB)
               The BIRD databases (33 GB) are downloaded by pipeline_v3.sh from Hugging Face.

Files that already exist are kept unless --overwrite. W&B Artifacts need read access to the project (WANDB_ENTITY
and WANDB_PROJECT in .env); every source is also public, see docs/DATA_SOURCES.md.
The Artifacts are read through the public API, with no W&B run, so fetching writes nothing to the project.
`make results` and `make v3-sources` run the two commands below.

Usage:
  python scripts/fetch_inputs.py results [--overwrite]
  python scripts/fetch_inputs.py v3-sources --dest ~/v3src [--overwrite]
"""
import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

from _common import DATA, ENTITY, PROJECT, RESULTS, require_entity

SPIDER_ZIP_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"  # https://yale-lily.github.io/spider ("Spider Dataset")


def place(src: Path, dst: Path, overwrite: bool) -> str:
    """Copy src to dst unless dst exists and overwrite is off; returns "fetched" or "kept"."""
    if dst.exists() and not overwrite:
        return "kept"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "fetched"


def artifact_files(name: str) -> tuple[Path, list[Path], tempfile.TemporaryDirectory]:
    """Download an Artifact (name:alias) into a temporary folder: (its root, its files, the folder to clean up)."""
    import wandb
    tmp = tempfile.TemporaryDirectory()
    art = wandb.Api(timeout=120).artifact(f"{ENTITY}/{PROJECT}/{name}")  # a long timeout for large Artifacts
    root = Path(art.download(root=tmp.name))
    # the version printed is what :latest resolved to at fetch time
    print(f"{name} ({art.version}): {len(list(root.rglob('*')))} entries")
    return root, [p for p in root.rglob("*") if p.is_file()], tmp


def fetch_results(overwrite: bool) -> None:
    """The logged results and the v3 test sets, copied file by file into results/ and data/."""
    counts = {"fetched": 0, "kept": 0}
    for name, dest in (("pipeline-results:latest", RESULTS), ("lenient-rescore:latest", RESULTS / "lenient"),
                       ("gate-report:latest", RESULTS / "gate"), ("text2sql-tests-ja:latest", DATA)):
        root, files, tmp = artifact_files(name)
        for f in files:
            counts[place(f, dest / f.relative_to(root), overwrite)] += 1
        tmp.cleanup()
    print(f"{counts['fetched']} files fetched, {counts['kept']} already present (kept; --overwrite replaces them)")


def fetch_v3_sources(dest: Path, overwrite: bool) -> None:
    """The inputs of build_mix.py, where pipeline_v3.sh looks for them."""
    dest.mkdir(parents=True, exist_ok=True)
    root, _, tmp = artifact_files("text2sql-sources:latest")
    for src, dst in (("multispider/train_ja.json", "train_ja.json"), ("multispider/dev_ja.json", "dev_ja.json"),
                     ("bird/dev.json", "dev.json")):
        print(f"  {dst}: {place(root / src, dest / dst, overwrite)}")
    tmp.cleanup()
    root, _, tmp = artifact_files("bird-ja:latest")
    for split in ("train", "dev"):
        # the names build_mix.py reads (qingqiu: Qingqiu-MT-9B, the model that translated BIRD)
        out = RESULTS / "translate" / f"bird_{split}.qingqiu.jsonl"
        print(f"  {out.relative_to(RESULTS.parent)}: {place(root / f'bird_{split}.jsonl', out, overwrite)}")
    tmp.cleanup()
    zpath = dest / "spider_data.zip"
    if zpath.exists() and not overwrite:
        print("  spider_data.zip: kept")
    else:
        import gdown  # downloads a public Google Drive file by its id
        gdown.download(id=SPIDER_ZIP_ID, output=str(zpath), quiet=True)
        print("  spider_data.zip: fetched")
    # a truncated or wrong download fails here, not later in build_mix.py
    with zipfile.ZipFile(zpath) as z:
        dbs = [n for n in z.namelist() if n.startswith("spider_data/database/") and n.endswith(".sqlite")]
    assert len(dbs) >= 166, f"spider_data.zip holds {len(dbs)} databases, expected 166 (train + dev)"
    print(f"  spider_data.zip: {len(dbs)} databases, {zpath.stat().st_size / 1e6:.0f} MB")


def main() -> None:
    """Fetch one group of inputs: results or v3-sources."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["results", "v3-sources"])
    ap.add_argument("--dest", type=Path, default=Path.home() / "v3src", help="v3-sources: where pipeline_v3.sh reads them")
    ap.add_argument("--overwrite", action="store_true", help="replace files that already exist")
    args = ap.parse_args()
    require_entity()
    if args.what == "results":
        fetch_results(args.overwrite)
    else:
        fetch_v3_sources(args.dest.expanduser(), args.overwrite)


if __name__ == "__main__":
    main()
