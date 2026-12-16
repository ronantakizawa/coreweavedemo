"""Fetch what a fresh clone needs: the logged results, the training mix's sources and the test databases.

  results      the logged results, so every number in the W&B Report can be checked on a laptop (make report):
               evaluations, re-scored results and training numbers into results/, the v3 test sets into data/.
               From the project's W&B Artifacts when WANDB_ENTITY is set and the account can read them (all of
               results/); otherwise from the GitHub release, no key needed (results.zip: the files the report check
               and the console's business page read).
  v3-sources   the inputs of the v3 training mix (build_mix.py), all public:
                 MultiSpider's Japanese questions (Hugging Face dreamerdeo/multispider) -> <dest>/train_ja.json, dev_ja.json
                 BIRD dev's questions (Hugging Face birdsql/bird_sql_dev_20251106)      -> <dest>/dev.json
                 our Japanese translation of BIRD (the GitHub release, bird_ja.zip)      -> results/translate/
                 the Spider databases (the official Google Drive zip, 206 MB)            -> <dest>/spider_data.zip
  test-dbs     the SQLite databases of the v3 test sets, in the layout their paths expect (set V3DB to <dest> in .env):
                 Spider dev's 20 (from spider_data.zip, fetched into --src if missing) -> <dest>/spider_data/database/
                 BIRD dev's 11 and the manufacturing test's two BIRD train databases
                 (Hugging Face prem-research/birdbench, 1.6 GB)                         -> <dest>/bird/
               --all adds every other Spider and BIRD train database (35 GB in all), which only rebuilding the
               training mix needs. Then it checks that every database the test sets in data/ name is there.

Every download is checked against the size and SHA-256 it had when the report was made (Hugging Face files are also
pinned to a revision), so a changed source stops the fetch instead of changing the results. Files already present are
kept unless --overwrite. W&B Artifacts are read through the public API, with no W&B run: fetching writes nothing to
the project. docs/DATA_SOURCES.md lists every source and its license.

Usage:
  python scripts/fetch_inputs.py results [--from auto|wandb|release] [--overwrite]
  python scripts/fetch_inputs.py v3-sources [--dest ~/v3src] [--overwrite]
  python scripts/fetch_inputs.py test-dbs [--dest ~/v3db] [--src ~/v3src] [--all] [--overwrite]
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from _common import DATA, ENTITY, PROJECT, RESULTS, ROOT, require_entity

RELEASE = "https://github.com/ronantakizawa/coreweavedemo/releases/download/results-2026-12-16b"
# release file -> (bytes, SHA-256), as uploaded
RELEASE_FILES = {"results.zip": (3490196, "58b99e818437bd11881a7dc98bc94fc418d5b29aa8300f8df953feed7bf7b8d2"),
                 "bird_ja.zip": (1156161, "19ee64c4f06b6156d835e209bee7e6c9a3fd37edfc78bf9bb795e2528e8237a0")}
# (Hugging Face dataset, revision, file in it, local name, bytes, SHA-256): build_mix.py's question files
HF_SOURCES = [
    ("dreamerdeo/multispider", "8e159f59bf5ba1f4e89977cece36402f84925405",
     "dataset/multispider/with_english_value/train_ja.json", "train_ja.json", 30923262,
     "1465fafc4467c7910919ba72b9c900b0c999b263b694b6298c44503bf53ed7e8"),
    ("dreamerdeo/multispider", "8e159f59bf5ba1f4e89977cece36402f84925405",
     "dataset/multispider/with_english_value/dev_ja.json", "dev_ja.json", 2426303,
     "7cf629766f903a42e3f31ba12fba8bb3bd86f952a650d5b29f2f2d4551d84d25"),
    ("birdsql/bird_sql_dev_20251106", "3c11fb193e5439b338e23677fa0aae11e8b85db9",
     "data/dev_20251106-00000-of-00001.json", "dev.json", 946793,
     "ffd8018378ddb1a8794753e0a31cfc81862ff7318a5184c22f3dc4ce03a03feb"),
]
# The official Spider zip on Google Drive (linked from https://yale-lily.github.io/spider): file ID, bytes, SHA-256
SPIDER_ZIP = ("1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J", 205800266,
              "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b")
# BIRD's databases as this Hugging Face dataset stores them, at a pinned revision:
# validation/dev_databases/<db>/<db>.sqlite and train/train_databases/<db>/<db>.sqlite
BIRDBENCH = ("prem-research/birdbench", "4d033eb86e648b20a6cad11fe1c51b46cc0e185d")
MANUFACTURING_DBS = ("works_cycles", "beer_factory")  # the BIRD train databases of the manufacturing test
TEST_SETS = ("manufacturing_ja", "spider_dev_ja", "bird_dev_ja", "bird_dev_ja_flagged")  # data/<name>.jsonl


def place(src: Path, dst: Path, overwrite: bool) -> str:
    """Copy src to dst unless dst exists and overwrite is off; returns "fetched" or "kept"."""
    if dst.exists() and not overwrite:
        return "kept"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "fetched"


def verify(path: Path, size: int, sha256: str) -> None:
    """Stop unless the file is the one the report was made with."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):  # 1 MB at a time: some files are large
            digest.update(block)
    if path.stat().st_size != size or digest.hexdigest() != sha256:
        raise SystemExit(f"{path}: {path.stat().st_size} bytes, SHA-256 {digest.hexdigest()}; expected {size} bytes, "
                         f"{sha256}. The source changed, so nothing more is fetched.")


def unzip(zpath: Path, prefixes: tuple[str, ...], dest: Path, overwrite: bool) -> dict:
    """Extract the zip's files under any of prefixes into dest, at the same paths. A path that could land outside dest
    (absolute, or with ..) stops the extraction. Returns the counts fetched and kept."""
    counts = {"fetched": 0, "kept": 0}
    with zipfile.ZipFile(zpath) as z, tempfile.TemporaryDirectory() as tmp:
        for info in z.infolist():
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise SystemExit(f"{zpath.name}: unsafe path {name!r}")
            if not info.is_dir() and name.startswith(prefixes):
                counts[place(Path(z.extract(info, tmp)), dest / name, overwrite)] += 1
    return counts


def release_file(name: str, tmp: str) -> Path:
    """Download one file of the GitHub release into the folder tmp and verify it."""
    import httpx
    out = Path(tmp) / name
    # GitHub answers a release download with a redirect to its file storage
    with httpx.stream("GET", f"{RELEASE}/{name}", follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    verify(out, *RELEASE_FILES[name])
    return out


def fetch_results_wandb(overwrite: bool) -> None:
    """The logged results, the v3 test sets and v3.1's targeted examples from the project's W&B Artifacts (their latest
    versions)."""
    import wandb
    require_entity()
    api = wandb.Api(timeout=120)  # a long timeout for large Artifacts
    counts = {"fetched": 0, "kept": 0}
    for name, dest in (("pipeline-results:latest", RESULTS), ("lenient-rescore:latest", RESULTS / "lenient"),
                       ("text2sql-tests-ja:latest", DATA), ("bird-dev-ja-flagged:latest", DATA),
                       ("sft-measure-v31:latest", DATA)):
        art = api.artifact(f"{ENTITY}/{PROJECT}/{name}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(art.download(root=tmp))
            files = [p for p in root.rglob("*") if p.is_file()]
            print(f"{name} ({art.version}): {len(files)} files")  # the version :latest resolved to
            for f in files:
                counts[place(f, dest / f.relative_to(root), overwrite)] += 1
    print(f"{counts['fetched']} files fetched, {counts['kept']} already present (kept; --overwrite replaces them)")


def fetch_results(source: str, overwrite: bool) -> None:
    """From W&B when asked (source wandb), or when WANDB_ENTITY is set and its project readable (auto); otherwise
    from the GitHub release, whose files are the same as W&B's."""
    if source == "wandb" or (source == "auto" and ENTITY):
        try:
            return fetch_results_wandb(overwrite)
        except Exception as e:  # noqa: BLE001 - no API key, or a project this account can't read (another account's)
            if source == "wandb":
                raise
            print(f"W&B project {ENTITY}/{PROJECT} not readable ({type(e).__name__}): fetching the GitHub release")
    with tempfile.TemporaryDirectory() as tmp:
        counts = unzip(release_file("results.zip", tmp), ("results/", "data/"), ROOT, overwrite)
    print(f"results.zip: {counts['fetched']} files fetched, {counts['kept']} already present (kept; --overwrite "
          "replaces them)")


def spider_zip(src: Path, overwrite: bool) -> Path:
    """The official Spider zip in the folder src, downloaded from Google Drive unless it's there."""
    zpath = src / "spider_data.zip"
    if zpath.exists() and not overwrite:
        print("  spider_data.zip: kept")
    else:
        import gdown  # downloads a public Google Drive file by its ID
        src.mkdir(parents=True, exist_ok=True)
        gdown.download(id=SPIDER_ZIP[0], output=str(zpath), quiet=True)
        print("  spider_data.zip: fetched")
    verify(zpath, *SPIDER_ZIP[1:])
    return zpath


def fetch_v3_sources(dest: Path, overwrite: bool) -> None:
    """build_mix.py's question files and the Spider zip into dest, our BIRD translation into results/translate/."""
    from huggingface_hub import hf_hub_download
    dest.mkdir(parents=True, exist_ok=True)
    for repo, revision, path, name, size, sha256 in HF_SOURCES:
        if (dest / name).exists() and not overwrite:
            print(f"  {name}: kept")
            continue
        # into the Hugging Face cache at the pinned revision, then copied; token=False: public data, no login
        cached = Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision, token=False))
        verify(cached, size, sha256)
        print(f"  {name}: {place(cached, dest / name, overwrite)} ({repo})")
    with tempfile.TemporaryDirectory() as tmp:
        counts = unzip(release_file("bird_ja.zip", tmp), ("results/translate/",), ROOT, overwrite)
    print(f"  results/translate/: {counts['fetched']} files fetched, {counts['kept']} kept (bird_ja.zip)")
    spider_zip(dest, overwrite)


def fetch_test_dbs(dest: Path, src: Path, everything: bool, overwrite: bool) -> None:
    """The test sets' databases into dest (Spider's from its zip, BIRD's from Hugging Face), then check their paths."""
    from huggingface_hub import snapshot_download
    zpath = spider_zip(src, overwrite)
    if everything:
        dbs = ("spider_data/database/",)
    else:  # Spider dev's databases, as the zip's own dev.json names them (spider_dev_ja's 20)
        with zipfile.ZipFile(zpath) as z:
            dbs = tuple(sorted({f"spider_data/database/{r['db_id']}/" for r in json.loads(z.read("spider_data/dev.json"))}))
    counts = unzip(zpath, dbs, dest, overwrite)
    print(f"  spider_data/database/: {counts['fetched']} files fetched, {counts['kept']} kept")
    train = ["train/train_databases/*/*.sqlite"] if everything else [
        f"train/train_databases/{db}/{db}.sqlite" for db in MANUFACTURING_DBS]
    # files already in local_dir are checked and skipped; force_download fetches them again
    snapshot_download(BIRDBENCH[0], repo_type="dataset", revision=BIRDBENCH[1], local_dir=dest / "bird",
                      allow_patterns=["validation/dev_databases/*/*.sqlite", *train], force_download=overwrite,
                      token=False)
    bird = dest / "bird"
    n_dev, n_train = (len(list(bird.glob(f"{s}/*/*.sqlite"))) for s in ("validation/dev_databases",
                                                                        "train/train_databases"))
    print(f"  bird/: {n_dev} dev databases, {n_train} train databases ({BIRDBENCH[0]})")
    # every database the test sets name, at its path under dest (agent.db_path resolves .../v3db/<path> under V3DB)
    names = [n for n in TEST_SETS if (DATA / f"{n}.jsonl").exists()]
    if not names:
        print("  no test sets in data/ yet (make results), so their databases weren't checked")
        return
    paths = {json.loads(line)["db"].split("/v3db/", 1)[1] for n in names for line in open(DATA / f"{n}.jsonl")}
    missing = sorted(p for p in paths if not (dest / p).exists())
    if missing:
        raise SystemExit(f"{len(missing)} of the test sets' {len(paths)} databases are missing from {dest}: "
                         f"{missing[:5]}")
    print(f"  all {len(paths)} databases of {', '.join(names)} are in {dest}")


def main() -> None:
    """Fetch one group of inputs: results, v3-sources or test-dbs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["results", "v3-sources", "test-dbs"])
    ap.add_argument("--from", dest="source", choices=["auto", "wandb", "release"], default="auto",
                    help="results: auto tries the W&B project when WANDB_ENTITY is set, then the GitHub release")
    ap.add_argument("--dest", type=Path, help="v3-sources: default ~/v3src; test-dbs: default ~/v3db")
    ap.add_argument("--src", type=Path, default=Path.home() / "v3src",
                    help="test-dbs: the folder with spider_data.zip (fetched there if missing)")
    ap.add_argument("--all", dest="everything", action="store_true",
                    help="test-dbs: every Spider and BIRD train database too (35 GB), for build_mix.py")
    ap.add_argument("--overwrite", action="store_true", help="replace files already present")
    args = ap.parse_args()
    if args.what == "results":
        fetch_results(args.source, args.overwrite)
    elif args.what == "v3-sources":
        fetch_v3_sources((args.dest or Path.home() / "v3src").expanduser(), args.overwrite)
    else:
        fetch_test_dbs((args.dest or Path.home() / "v3db").expanduser(), args.src.expanduser(), args.everything,
                       args.overwrite)


if __name__ == "__main__":
    main()
