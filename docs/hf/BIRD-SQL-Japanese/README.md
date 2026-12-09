---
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
dataset_info:
  features:
  - name: question_id
    dtype: int64
  - name: db_id
    dtype: string
  - name: question
    dtype: string
  - name: question_original
    dtype: string
  - name: evidence
    dtype: string
  - name: SQL
    dtype: string
  - name: difficulty
    dtype: string
  - name: kept_values
    list: string
  - name: quality_flags
    list: string
  - name: retried
    dtype: bool
  splits:
  - name: train
    num_bytes: 4842827
    num_examples: 9428
  - name: dev
    num_bytes: 1010641
    num_examples: 1534
  download_size: 2056771
  dataset_size: 5853468
---

# BIRD-SQL (Japanese Translation)

## Dataset Description

This is a Japanese translation of the questions in [BIRD](https://bird-bench.github.io/), a large-scale text-to-SQL
benchmark over real-world databases: all 9,428 training questions and the 1,534 dev questions (revision
2025-11-06). It was translated with [Qingqiu-MT-9B](https://huggingface.co/WPS-Qingqiu/Qingqiu-MT-9B), an open-weight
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
- **Translation Model:** [Qingqiu-MT-9B](https://huggingface.co/WPS-Qingqiu/Qingqiu-MT-9B) (WPS-Qingqiu, Apache 2.0)
- **Translation Method:** vLLM batch inference on 1x NVIDIA H200, greedy decoding, rule-based checks with an automatic retry
- **Date:** December 2026
- **Source Language:** English
- **Target Language:** Japanese (日本語)
- **Total Entries:** 10,962 (9,428 train + 1,534 dev; every public BIRD question)
- **Passed all checks:** 97.1% (10,639 of 10,962); the rest are included and marked in `quality_flags`

## Dataset Structure

Two splits: `train` (9,428 questions over 69 databases) and `dev` (1,534 questions over 11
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
{
  "question_id": 22,
  "db_id": "california_schools",
  "question": "Contra Costaで、受験者数が最も多い学校はどこですか？",
  "question_original": "Which school in Contra Costa has the highest number of test takers?",
  "evidence": "",
  "SQL": "SELECT sname FROM satscores WHERE cname = 'Contra Costa' AND sname IS NOT NULL ORDER BY NumTstTakr DESC LIMIT 1",
  "difficulty": "simple",
  "kept_values": [
    "Contra Costa"
  ],
  "quality_flags": [],
  "retried": false
}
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
| train | 9,428 | 69 | 5,722 | 319 | 277 (2.9%) |
| dev | 1,534 | 11 | 936 | 57 | 46 (3.0%) |

Dev difficulty: 860 simple, 443 moderate, 231 challenging.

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
| Qingqiu-MT-9B (chosen) | 85.2 | 0.898 | 36.6 | 94.7% | 1.9% |
| gpt-oss-120b | 78.2 | 0.904 | 39.8 | 87.7% | 4.5% |
| Lumen | 90.6 | 0.901 | 36.1 | 33.0% | 21.3% |

Translation quality was close across the three. Value preservation decided it: a translated value (France → フランス)
no longer matches the database, so the SQL stops answering the question. Lumen, the strongest general translator,
translated most values; Qingqiu-MT-9B kept the most.

### Checks on every translation

Every output was checked; a failing translation was regenerated once with a repetition and frequency penalty, and the
better of the two was kept. Remaining flags:

| Flag | Count | Meaning |
|---|---|---|
| `missing_value` | 264 | a value the SQL compares against is no longer in the question |
| `missing_number` | 25 | a number from the question is missing |
| `untranslated` | 22 | mostly left in English |
| `loop` | 14 | repeated characters or phrases |
| `low_japanese` | 3 | too little Japanese text |

## Supported Tasks

- Japanese text-to-SQL (training and evaluation)
- Cross-lingual schema linking (Japanese questions over English schemas and values)
- Japanese data-analytics assistants and agents

## License

**CC BY-SA 4.0** (same as the original BIRD dataset)

This derivative work is shared under the same license (ShareAlike). The official BIRD dev release on Hugging Face is
CC BY-SA 4.0; the BIRD paper's datasheet mentions CC BY-NC 4.0, so check the original terms before commercial use. The
translations were generated with Qingqiu-MT-9B (Apache 2.0).

## Citation

If you use this dataset, please cite both the original dataset and this translation:

### Original Dataset Citation

```bibtex
@article{li2024can,
  title={Can LLM Already Serve as a Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs},
  author={Li, Jinyang and Hui, Binyuan and Qu, Ge and Yang, Jiaxi and Li, Binhua and Li, Bowen and Wang, Bailin and Qin, Bowen and Geng, Ruiying and Huo, Nan and others},
  journal={Advances in Neural Information Processing Systems},
  volume={36},
  year={2024}
}
```

### This Translation

```bibtex
@dataset{bird_sql_japanese2026,
  title={BIRD-SQL (Japanese Translation)},
  author={Ronan Takizawa},
  year={2026},
  url={https://huggingface.co/datasets/ronantakizawa/BIRD-SQL-Japanese},
  note={Japanese translation of the BIRD text-to-SQL questions using Qingqiu-MT-9B}
}
```

## Dataset Creation

### Translation Process

1. Loaded BIRD's train questions (9,428) and the 2025-11-06 dev revision (1,534)
2. For each question, listed the SQL string literals that appear in the question (the values to keep)
3. Translated each question with Qingqiu-MT-9B (vLLM, temperature 0), with an instruction to keep those values and all numbers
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
- 323 translations (2.9%) still fail a check; they are kept and marked in `quality_flags`
- BIRD's train annotations contain known errors; the dev set here is the corrected 2025-11-06 revision
- The translation model was chosen on Spider questions, which are shorter than BIRD's

## Acknowledgments

- **Original Dataset:** the BIRD team ([bird-bench.github.io](https://bird-bench.github.io/))
- **Translation Model:** WPS-Qingqiu ([Qingqiu-MT-9B](https://huggingface.co/WPS-Qingqiu/Qingqiu-MT-9B))
- **Human references for the model choice:** MultiSpider (Dou et al., 2023)

For issues or questions, please open an issue on the dataset repository.
