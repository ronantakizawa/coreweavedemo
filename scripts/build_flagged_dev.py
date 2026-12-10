"""The 46 flagged BIRD dev questions as a test set, built exactly like bird_dev_ja (build_mix.py): the same
translations, the same English evidence hint appended as 「（参考: …）」, and the same gold-SQL checks (it must run,
return a non-trivial result and take under 5 s). Only the selection differs: the rows whose translation is flagged,
where bird_dev_ja takes the clean ones. Evaluating both gives execution accuracy on clean vs flagged questions, the
split the BIRD-SQL-Japanese card recommends.

Usage (where the test databases are, i.e. the GPU VM):
  python scripts/build_flagged_dev.py --bird-ja results/translate --bird-dev-json ~/v3src/dev.json \
      --bird-dev-db ~/v3db/bird/validation/dev_databases
  python scripts/run_eval.py --models ... --glossary --split bird_dev_ja_flagged
Writes data/bird_dev_ja_flagged.jsonl and prints how many were kept, or dropped and why.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from _common import DATA
from build_mix import build, with_hint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bird-ja", type=Path, required=True, help="folder with bird_dev.qingqiu.jsonl")
    ap.add_argument("--bird-dev-json", type=Path, required=True, help="BIRD's dev.json")
    ap.add_argument("--bird-dev-db", type=Path, required=True, help="BIRD's dev_databases folder")
    a = ap.parse_args()
    dev = json.loads(a.bird_dev_json.read_text())
    items = []
    for line in (a.bird_ja / "bird_dev.qingqiu.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r["flags"]:
            continue
        src = dev[int(r["id"].rsplit("-", 1)[1])]  # bird-dev-<index in dev.json>
        assert src["question"] == r["question"], f"{r['id']} does not match dev.json"
        items.append({"kind": "test", "split": "bird_dev_ja_flagged", "category": src["difficulty"],
                      "db_id": r["db_id"], "path": str(a.bird_dev_db / r["db_id"] / f"{r['db_id']}.sqlite"),
                      "question": with_hint(r["ja"], r["evidence"]), "sql": r["sql"], "id": r["id"]})
    stats, tests = Counter(), []
    for it in items:
        res = build(it)
        stats["kept" if res["ok"] else res["reason"]] += 1
        if res["ok"]:
            tests.append(res["test"])
    (DATA / "bird_dev_ja_flagged.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tests))
    print(f"{len(items)} flagged dev questions: {dict(stats)} -> data/bird_dev_ja_flagged.jsonl")


if __name__ == "__main__":
    main()
