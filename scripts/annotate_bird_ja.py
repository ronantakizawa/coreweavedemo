"""BIRD-SQL-Japanese v1.1: two columns that say what a value or number check actually found, per question.

The released quality_flags stay as they are. This adds:
  lost_values   the kept values not found verbatim (ignoring case) in the Japanese question, each with its kind:
                  not_a_word_in_english  the English question has it only inside a longer word (California for the
                                         SQL's 'CA', senators for 'sen'): the English task already has to infer it
                  common_word            a standalone lowercase English word, translated (phone -> 電話)
                  name                   a standalone capitalized name, place, language or day (Orange -> オレンジ郡)
                  code_or_date           a standalone code, abbreviation or date (NBA, 8/29/2013 -> 2013年8月29日)
  number_check  how the English question's numbers came through:
                  none           the question has no number
                  verbatim       every number appears as written
                  reformatted    the same values, formatted differently (559852396 -> 559,852,396; 07 -> 7)
                  converted      the same quantity in another unit, scale or clock (1 Billion -> 10億, 1.80m -> 180cm,
                                 1 pm -> 13時, "more than 1" -> 2つ以上); found by the rule below, reviewed by hand
                  source_typo    the translation fixed a typo in BIRD's English (7/13/994 -> 1994年7月13日)
                  changed        the Japanese drops a number or states a different one (reviewed by hand)
The rule compares numeric values (thousands separators, leading zeros, full-width digits removed); every question it
can't match was reviewed by hand, and REVIEWED pins those labels, so a data change can't silently relabel a row.

Input: the released Parquet files (publish_hf_dataset.py). Output: the same files plus the two columns, in
--out/data/; --push uploads them. flagged_dev_report.py groups the flagged dev questions by lost_values, and
tests/test_translate.py checks value_kind and number_check.

Usage: python scripts/annotate_bird_ja.py [--src DIR] [--out DIR] [--push]
  --src   the released dataset (default: downloaded from Hugging Face)
  --push  upload the annotated files and the card (HF_API in .env)
"""
import argparse
import collections
import re
from decimal import Decimal
from pathlib import Path

from _common import ROOT

REPO = "ronantakizawa/BIRD-SQL-Japanese"
FW = str.maketrans("０１２３４５６７８９，．", "0123456789,.")  # full-width digits, comma and period -> ASCII
KANJI = dict(zip("一二三四五六七八九十", range(1, 11)))  # kanji numerals 1 to 10 (三つ) count as numbers
NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")  # a number: digits, optional thousands separators and decimals
KINDS = ("name", "common_word", "code_or_date", "not_a_word_in_english")  # a row's kind: its first kind in this order
# questions whose numeric values the rule can't match in the Japanese, reviewed by hand (December 2026)
CHANGED = {("train", 1890): "drops the match id 501219",
           ("train", 467): "12/30/2003 becomes 2003年3月30日"}
TYPO = {("train", 6912): "7/13/994 becomes 1994年7月13日", ("dev", 1186): "01/01/197 becomes 1977年1月1日"}
CONVERTED = {"train": {438, 1027, 1175, 1355, 1660, 2307, 2551, 2677, 2876, 3073, 3500, 3694, 3700, 3708, 3711, 3740,
                       3888, 3904, 3925, 3945, 3947, 3951, 4735, 5143, 5202, 5777, 6296, 6488, 6849, 7734, 8256, 8257,
                       8325, 9363},
             "dev": {922, 1046}}
# (split, question_id) -> its hand-reviewed number_check label
REVIEWED = {**{k: "changed" for k in CHANGED}, **{k: "source_typo" for k in TYPO},
            **{(sp, i): "converted" for sp, ids in CONVERTED.items() for i in ids}}


def value_kind(value: str, english: str, sql: str) -> str:
    """The kind of a kept value the Japanese lost, judged from how the English question spells it."""
    # occurrences that stand alone (case ignored): no letter or digit right before or right after
    alone = [m for m in re.finditer(re.escape(value), english, re.I)
             if not (m.start() and english[m.start() - 1].isalnum())
             and not (m.end() < len(english) and english[m.end()].isalnum())]
    if not alone:
        return "not_a_word_in_english"
    # a digit, all capitals (NBA) or a final period (an abbreviation): a code, abbreviation or date
    if any(c.isdigit() for c in value) or (value.isupper() and len(value) > 1) or value.endswith("."):
        return "code_or_date"
    word = english[alone[0].start():alone[0].end()]  # the value as the English question writes it
    if not word[0].isupper():
        return "common_word"
    if alone[0].start() == 0:  # capitalized only because it starts the question: go by the SQL literal
        lit = re.search(re.escape(value), sql, re.I)
        return "name" if lit and sql[lit.start()].isupper() else "common_word"
    return "name"


def lost_values(row: dict) -> list[dict]:
    """The kept values the Japanese question doesn't contain (case ignored, full-width characters normalized)."""
    ja = row["question"].translate(FW).lower()
    return [{"value": v, "kind": value_kind(v, row["question_original"], row["SQL"])}
            for v in row["kept_values"] if v.lower() not in ja]


def number_check(row: dict, split: str) -> str:
    """How the English question's numbers came through in the Japanese (the labels in the module docstring)."""
    english, ja = row["question_original"], row["question"].translate(FW)
    found = NUM.findall(english)
    if not found:
        return "none"
    ja_tokens = NUM.findall(ja)
    if all(t in ja_tokens for t in found):
        return "verbatim"
    # compare values, not spellings: separators dropped, leading zeros gone (Decimal("07") == 7), kanji 1 to 10
    values = {Decimal(t.replace(",", "")) for t in ja_tokens} | {Decimal(v) for k, v in KANJI.items() if k in ja}
    if all(Decimal(t.replace(",", "")) in values for t in found):
        return "reformatted"
    # the rule can't match: use the hand-reviewed label, or stop so that the row gets reviewed
    label = REVIEWED.get((split, row["question_id"]))
    if label is None:
        raise SystemExit(f"{split} {row['question_id']}: numbers differ and the row isn't reviewed; review it and add "
                         "it to CHANGED, TYPO or CONVERTED")
    return label


def annotate(rows: list[dict], split: str) -> list[dict]:
    return [{**r, "lost_values": lost_values(r), "number_check": number_check(r, split)} for r in rows]


def stats(data: dict[str, list[dict]]) -> dict:
    """Counts per split, printed for the card: lost values by kind, rows by kind, number_check labels, and the labels
    of the rows flagged missing_number."""
    s = {"values": collections.Counter(), "rows": collections.Counter(), "numbers": collections.Counter(),
         "numbers_flagged": collections.Counter()}
    for sp, rows in data.items():
        for r in rows:
            kinds = {v["kind"] for v in r["lost_values"]}
            for v in r["lost_values"]:
                s["values"][(sp, v["kind"])] += 1
            if kinds:
                s["rows"][(sp, next(k for k in KINDS if k in kinds))] += 1
            s["numbers"][(sp, r["number_check"])] += 1
            if "missing_number" in r["quality_flags"]:
                s["numbers_flagged"][(sp, r["number_check"])] += 1
    return s


def main() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, help="folder with data/{train,dev}-00000-of-00001.parquet (default: download)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "bird_ja_v1_1")
    ap.add_argument("--push", action="store_true", help="upload data/ and README.md from --out to Hugging Face")
    args = ap.parse_args()
    src = args.src
    if src is None:  # the released files, through the local Hugging Face cache
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=["data/*", "README.md"]))
    data, schema = {}, {}
    for sp in ("train", "dev"):
        table = pq.read_table(src / "data" / f"{sp}-00000-of-00001.parquet")
        schema[sp] = table.schema  # kept, so the released columns keep their exact types
        data[sp] = annotate(table.to_pylist(), sp)
    value_type = pa.list_(pa.struct([("value", pa.string()), ("kind", pa.string())]))  # lost_values: [{value, kind}]
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    for sp, rows in data.items():
        # the released schema plus the two columns at the end
        sch = schema[sp].append(pa.field("lost_values", value_type)).append(pa.field("number_check", pa.string()))
        pq.write_table(pa.Table.from_pylist(rows, schema=sch), args.out / "data" / f"{sp}-00000-of-00001.parquet")
    s = stats(data)
    for key in ("values", "rows", "numbers", "numbers_flagged"):
        print(key, dict(sorted(s[key].items())))
    print("wrote", args.out / "data")
    if args.push:
        from huggingface_hub import HfApi
        # the HF_API token, read straight from .env. upload_folder sends data/ and, if it is there, README.md from
        # --out (this script writes only data/, not the card)
        token = next(line.split("=", 1)[1].strip().strip("'\"") for line in (ROOT / ".env").read_text().splitlines()
                     if line.startswith("HF_API="))
        info = HfApi(token=token).upload_folder(
            folder_path=str(args.out), repo_id=REPO, repo_type="dataset", allow_patterns=["data/*", "README.md"],
            commit_message="v1.1: lost_values and number_check columns; document what each check does")
        print("pushed:", info.oid[:10] if hasattr(info, "oid") else info)


if __name__ == "__main__":
    main()
