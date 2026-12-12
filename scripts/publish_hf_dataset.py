"""Publish the Japanese translation of BIRD to Hugging Face: ronantakizawa/BIRD-SQL-Japanese.

Builds the train and dev splits from the translation outputs (results/translate/bird_{train,dev}.qingqiu.jsonl) and
BIRD's source files (question_id, difficulty), writes the dataset card from the measured numbers (counts, flags, the
translation bake-off), and pushes Parquet files with `datasets` (data/<split>-*.parquet), then the card.

Usage: python scripts/publish_hf_dataset.py [--dry-run]   (needs HF_API in .env; --dry-run writes the card only)

In the workflow: selfhosted/pipeline_translate.sh produces the translations (translate_questions.py, run with the
bake-off winner) and bakeoff.json (score_translations.py); annotate_bird_ja.py later adds the v1.1 columns to the
published files. The card's statistics, flag table and bake-off scores are computed from the data being published;
the WMT26 scores (in card()) and the counts written into the template's prose are typed in.
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _common  # noqa: E402,F401  (loads .env)

REPO = "ronantakizawa/BIRD-SQL-Japanese"
T = ROOT / "results" / "translate"  # the translation outputs and bakeoff.json
CARD = ROOT / "docs" / "hf" / "BIRD-SQL-Japanese" / "README.md"  # a copy of the card stays in the repo
MODEL = "Qingqiu-MT-9B"  # the bake-off winner, which translated BIRD
# BIRD's English sources on Hugging Face, (dataset repo, file): they carry question_id and difficulty
SOURCES = {"dev": ("birdsql/bird_sql_dev_20251106", "data/dev_20251106-00000-of-00001.json"),
           "train": ("premai-io/birdbench", "train/train.json")}


def rows(split: str) -> list[dict]:
    """One split's dataset rows: each translation joined, by position, with its BIRD source row."""
    from huggingface_hub import hf_hub_download
    src = json.loads(Path(hf_hub_download(SOURCES[split][0], SOURCES[split][1], repo_type="dataset")).read_text())
    out = [json.loads(line) for line in (T / f"bird_{split}.qingqiu.jsonl").read_text().splitlines()]
    # the two files must line up row by row: same length, same English question and SQL on every row
    assert len(src) == len(out) and all(s["question"] == o["question"] and s["SQL"] == o["sql"] for s, o in zip(src, out))
    # train has no question_id, so its row number stands in (the card says so). The translation's keep and flags
    # become kept_values and quality_flags.
    return [{"question_id": int(s.get("question_id", i)), "db_id": o["db_id"], "question": o["ja"],
             "question_original": o["question"], "evidence": s.get("evidence", ""), "SQL": s["SQL"],
             "difficulty": s.get("difficulty", ""), "kept_values": o["keep"], "quality_flags": o["flags"],
             "retried": bool(o["retried"])} for i, (s, o) in enumerate(zip(src, out))]


def card(data: dict[str, list[dict]]) -> str:
    """The dataset card: TEMPLATE filled with numbers computed from the data and the bake-off."""
    bake = json.loads((T / "bakeoff.json").read_text())
    n = {k: len(v) for k, v in data.items()}
    total = sum(n.values())
    ok = sum(not r["quality_flags"] for v in data.values() for r in v)  # translations that passed every check
    flags = collections.Counter(f for v in data.values() for r in v for f in r["quality_flags"])
    stat = lambda split, f: f(data[split])  # noqa: E731
    diff = collections.Counter(r["difficulty"] for r in data["dev"])  # only dev has difficulty labels
    # a readable example: the first clean dev row with kept values, a short question and capitalized values (names)
    ex = next(r for r in data["dev"] if not r["quality_flags"] and r["kept_values"] and len(r["question_original"]) < 160
              and all(v[:1].isupper() for v in r["kept_values"]))
    example = json.dumps({k: ex[k] for k in ("question_id", "db_id", "question", "question_original", "evidence", "SQL",
                                             "difficulty", "kept_values", "quality_flags", "retried")},
                         ensure_ascii=False, indent=2)
    # display names by bakeoff.json key, and each model's English->Japanese score in the WMT26 human evaluation
    names = {"qingqiu": "Qingqiu-MT-9B", "lumen": "Lumen", "gpt-oss": "gpt-oss-120b"}
    wmt = {"qingqiu": "85.2", "lumen": "90.6", "gpt-oss": "78.2"}
    # sorted by values kept, the criterion that decided the bake-off
    bake_rows = "\n".join(
        f"| {names[m]}{' (chosen)' if m == bake['winner'] else ''} | {wmt[m]} | {s['comet']:.3f} | {s['chrf']:.1f} | "
        f"{s['values_kept']:.1%} | {s['flagged']:.1%} |"
        for m, s in sorted(bake["systems"].items(), key=lambda kv: -kv[1]["values_kept"]))
    flag_rows = "\n".join(f"| `{f}` | {c:,} | {DESC[f]} |" for f, c in flags.most_common())
    per_split = "\n".join(
        f"| {s} | {n[s]:,} | {len({r['db_id'] for r in data[s]})} | "
        f"{sum(bool(r['kept_values']) for r in data[s]):,} | {sum(r['retried'] for r in data[s]):,} | "
        f"{sum(bool(r['quality_flags']) for r in data[s]):,} ({sum(bool(r['quality_flags']) for r in data[s]) / n[s]:.1%}) |"
        for s in ("train", "dev"))
    flagged_note = (f"{total - ok:,} translations ({(total - ok) / total:.1%}) still fail a check; they are kept and "
                    "marked in `quality_flags`")
    return TEMPLATE.format(
        flagged_note=flagged_note,
        total=total, n_train=n["train"], n_dev=n["dev"], ok=ok, ok_rate=ok / total, example=example,
        per_split=per_split, flag_rows=flag_rows, bake_rows=bake_rows,
        simple=diff.get("simple", 0), moderate=diff.get("moderate", 0), challenging=diff.get("challenging", 0),
        model=MODEL, dbs_train=stat("train", lambda v: len({r["db_id"] for r in v})),
        dbs_dev=stat("dev", lambda v: len({r["db_id"] for r in v})))


# what each quality flag means, for the card's flag table (translate_questions.flags sets the flags)
DESC = {"missing_value": "a value the SQL compares against is no longer in the question",
        "missing_number": "a number from the question is missing",
        "untranslated": "mostly left in English", "low_japanese": "too little Japanese text",
        "loop": "repeated characters or phrases", "length": "length far from the source",
        "multiline": "more than one line", "empty": "no output"}

# The card: YAML front matter for the Hub (license, tags, and configs mapping each split to its Parquet files), then
# Markdown. card() fills the {name} fields with str.format; {{ and }} are literal braces (in the BibTeX).
TEMPLATE = """---
language:
- ja
- en
license: cc-by-sa-4.0
size_categories:
- 10K<n<100K
task_categories:
- table-question-answering
- text-generation
pretty_name: BIRD-SQL (Japanese Translation)
tags:
- text-to-sql
- sql
- nl2sql
- japanese
- translation
- bird
- database
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: dev
    path: data/dev-*
---

# BIRD-SQL (Japanese Translation)

## Dataset Description

This is a Japanese translation of the questions in [BIRD](https://bird-bench.github.io/), a large-scale text-to-SQL
benchmark over real-world databases: all {n_train:,} training questions and the {n_dev:,} dev questions (revision
2025-11-06). It was translated with [{model}](https://huggingface.co/WPS-Qingqiu/Qingqiu-MT-9B), an open-weight
translation model, served with vLLM on one NVIDIA H200. The model was chosen in a bake-off against human Japanese
translations (see Translation Quality).

Values that the SQL compares against (names, categories, codes) are kept exactly as they appear in the English
question, so every original SQL query still answers the translated question.

### Original Dataset

- **Original Authors:** Jinyang Li, Binyuan Hui, Ge Qu, et al. (the BIRD team)
- **Original Dataset:** [BIRD-SQL](https://bird-bench.github.io/). Dev: [birdsql/bird_sql_dev_20251106](https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106); train: BIRD's train set, here via the [premai-io/birdbench](https://huggingface.co/datasets/premai-io/birdbench) mirror
- **License:** CC BY-SA 4.0

### Translation Details

- **Translated by:** Ronan Takizawa
- **Translation Model:** [{model}](https://huggingface.co/WPS-Qingqiu/Qingqiu-MT-9B) (WPS-Qingqiu, Apache 2.0)
- **Translation Method:** vLLM batch inference on 1x NVIDIA H200, greedy decoding, rule-based checks with an automatic retry
- **Date:** December 2026
- **Source Language:** English
- **Target Language:** Japanese (日本語)
- **Total Entries:** {total:,} ({n_train:,} train + {n_dev:,} dev; every public BIRD question)
- **Passed all checks:** {ok_rate:.1%} ({ok:,} of {total:,}); the rest are included and marked in `quality_flags`

## Dataset Structure

Two splits: `train` ({n_train:,} questions over {dbs_train} databases) and `dev` ({n_dev:,} questions over {dbs_dev}
databases; no database appears in both).

Each entry contains 10 fields:

- `question_id`: BIRD's question id (dev), or the row number in BIRD's train.json (train)
- `db_id`: the BIRD database the question is about
- `question`: question (translated to Japanese)
- `question_original`: original English question
- `evidence`: BIRD's external-knowledge hint (English, not translated)
- `SQL`: gold SQL query (unchanged)
- `difficulty`: `simple`, `moderate` or `challenging` (dev only; empty for train)
- `kept_values`: values from the SQL that appear in the question and were kept verbatim
- `quality_flags`: checks the translation still fails after the retry (an empty list means it passed all of them)
- `retried`: whether the translation was regenerated after failing a check

### Example Entry

```json
{example}
```

### Databases

The SQLite databases are not included. Download them from [BIRD](https://bird-bench.github.io/) (the dev package is
linked from the [dev dataset card](https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106)). The `SQL` field
runs on them unchanged, because the questions keep the database values verbatim.

## How to Load

```python
from datasets import load_dataset

# Load the dataset
dataset = load_dataset("ronantakizawa/BIRD-SQL-Japanese")

# Japanese question, original English, and the gold SQL
print(dataset["train"][0]["question"])
print(dataset["train"][0]["question_original"])
print(dataset["train"][0]["SQL"])

# Keep only translations that passed every check
clean = dataset.filter(lambda x: len(x["quality_flags"]) == 0)
```

## Dataset Statistics

| Split | Questions | Databases | With kept values | Retried | Still flagged |
|---|---|---|---|---|---|
{per_split}

Dev difficulty: {simple:,} simple, {moderate:,} moderate, {challenging:,} challenging.

## Translation Quality

### Choosing the translation model

Three open-weight models were compared on Spider's 1,034 dev questions, which have human Japanese translations
([MultiSpider](https://huggingface.co/datasets/dreamerdeo/multispider), Dou et al., AAAI 2023). The candidates were the
two best released open-weight models for English→Japanese in the WMT26 human evaluation, plus gpt-oss-120b. Each was
scored with
COMET ([Unbabel/wmt22-comet-da](https://huggingface.co/Unbabel/wmt22-comet-da)) and chrF against the human
translations, and on how many database values it kept:

| Model | WMT26 en→ja (human) | COMET | chrF | Values kept | Still flagged |
|---|---|---|---|---|---|
{bake_rows}

Translation quality was close across the three. Value preservation decided it: a translated value (France → フランス)
no longer matches the database, so the SQL stops answering the question. Lumen, the strongest general translator,
translated most values; {model} kept the most.

### Checks on every translation

Every output was checked; a failing translation was regenerated once with a repetition and frequency penalty, and the
better of the two was kept. Remaining flags:

| Flag | Count | Meaning |
|---|---|---|
{flag_rows}

## Supported Tasks

- Japanese text-to-SQL (training and evaluation)
- Cross-lingual schema linking (Japanese questions over English schemas and values)
- Japanese data-analytics assistants and agents

## License

**CC BY-SA 4.0** (same as the original BIRD dataset)

This derivative work is shared under the same license (ShareAlike). The official BIRD dev release on Hugging Face is
CC BY-SA 4.0; the BIRD paper's datasheet mentions CC BY-NC 4.0, so check the original terms before commercial use. The
translations were generated with {model} (Apache 2.0).

## Citation

If you use this dataset, please cite both the original dataset and this translation:

### Original Dataset Citation

```bibtex
@article{{li2024can,
  title={{Can LLM Already Serve as a Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs}},
  author={{Li, Jinyang and Hui, Binyuan and Qu, Ge and Yang, Jiaxi and Li, Binhua and Li, Bowen and Wang, Bailin and Qin, Bowen and Geng, Ruiying and Huo, Nan and others}},
  journal={{Advances in Neural Information Processing Systems}},
  volume={{36}},
  year={{2024}}
}}
```

### This Translation

```bibtex
@dataset{{bird_sql_japanese2026,
  title={{BIRD-SQL (Japanese Translation)}},
  author={{Ronan Takizawa}},
  year={{2026}},
  url={{https://huggingface.co/datasets/ronantakizawa/BIRD-SQL-Japanese}},
  note={{Japanese translation of the BIRD text-to-SQL questions using {model}}}
}}
```

## Dataset Creation

### Translation Process

1. Loaded BIRD's train questions (9,428) and the 2025-11-06 dev revision (1,534)
2. For each question, listed the SQL string literals that appear in the question (the values to keep)
3. Translated each question with {model} (vLLM, temperature 0), with an instruction to keep those values and all numbers
4. Checked every translation and regenerated the failures once (see Quality Assurance)
5. Kept the original English, the evidence and the SQL unchanged next to the translation

### Translation Prompt

The model's own prompt format, with this instruction:

```
Translate the following English text into Japanese. Strictly follow the instruction below. Output only the translation.

instruction:
This is a question a business user asks about a database. Translate it into natural Japanese, the way a Japanese
office worker would ask it. Keep these values exactly as written, without translating or changing them: "<values>".
Keep all numbers unchanged.

text:
<English question>
```

### Quality Assurance

- Kept values: each value must appear unchanged (case-insensitive)
- Numbers: each number must appear (full-width digits and kanji numerals for 1-10 accepted)
- Untranslated or low-Japanese output, repeated characters or phrases, extreme length ratio, extra lines, empty output
- Retry for flagged items: `frequency_penalty=0.5`, `repetition_penalty=1.3`; the candidate with fewer flags is kept
- The same checks flag 5 of the 1,034 human MultiSpider translations, all genuine value or number losses

## Limitations

- Machine translation: phrasing can be unnatural, and nuances of the English may be lost
- Values stay in English, so questions mix Japanese with English values (e.g. "Alameda郡", "Contra Costaで"). Japanese
  users would often write such values in Japanese. A kept value is occasionally a common word used in another sense
  (e.g. "average")
- `evidence`, table and column names, and database values are English
- {flagged_note}
- BIRD's train annotations contain known errors; the dev set here is the corrected 2025-11-06 revision
- The translation model was chosen on Spider questions, which are shorter than BIRD's

## Acknowledgments

- **Original Dataset:** the BIRD team ([bird-bench.github.io](https://bird-bench.github.io/))
- **Translation Model:** WPS-Qingqiu ([Qingqiu-MT-9B](https://huggingface.co/WPS-Qingqiu/Qingqiu-MT-9B))
- **Human references for the model choice:** MultiSpider (Dou et al., 2023)

For issues or questions, please open an issue on the dataset repository.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="write the card to docs/hf/ only; push nothing")
    args = ap.parse_args()
    data = {s: rows(s) for s in ("train", "dev")}
    text = card(data)
    CARD.parent.mkdir(parents=True, exist_ok=True)
    CARD.write_text(text)
    print(f"card: {CARD.relative_to(ROOT)} ({len(text):,} chars); train {len(data['train']):,}, dev {len(data['dev']):,}")
    if args.dry_run:
        return
    import yaml
    from datasets import Dataset, DatasetDict
    from huggingface_hub import HfApi, hf_hub_download
    token = os.environ["HF_API"]
    # writes data/<split>-*.parquet to the dataset repo, and a generated README.md with its own front matter
    DatasetDict({s: Dataset.from_list(v) for s, v in data.items()}).push_to_hub(
        REPO, token=token, private=False, commit_message="Add BIRD-SQL Japanese translation (train, dev)")
    # keep the dataset_info block push_to_hub generated (features, split sizes), as the other cards do
    generated = Path(hf_hub_download(REPO, "README.md", repo_type="dataset", token=token, force_download=True)).read_text()
    info = yaml.safe_load(generated.split("---")[1]).get("dataset_info")  # the front matter: between the first two ---
    # at most two splits: the card's Markdown tables contain --- too
    head, body = text.split("---", 2)[1], text.split("---", 2)[2]
    meta = yaml.safe_load(head)
    if info:
        meta["dataset_info"] = info
    # sort_keys=False keeps the template's key order; allow_unicode keeps 日本語 readable
    final = "---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True) + "---" + body
    CARD.write_text(final)
    HfApi(token=token).upload_file(path_or_fileobj=str(CARD), path_in_repo="README.md", repo_id=REPO,
                                   repo_type="dataset", commit_message="Dataset card")
    print(f"published https://huggingface.co/datasets/{REPO}")


if __name__ == "__main__":
    main()
