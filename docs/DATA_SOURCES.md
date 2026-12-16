# Data sources

Everything the demo trains or tests on: where it comes from, its license, its size, and how a fresh clone gets it.
Every download is pinned (a Hugging Face revision, or a size and SHA-256 checked by `scripts/fetch_inputs.py`), so a
fresh clone gets the files the results were made with. The code is MIT licensed ([LICENSE](../LICENSE)); the data
keeps the licenses below. The column "Artifact" names the W&B Artifacts that hold the exact versions in the author's
project, `ronantakizawa-demo/ja-text2sql` (private; the public sources and the GitHub release stand in for them).

| Data | Source | License | Size | How to get it | Artifact | Used for |
|---|---|---|---|---|---|---|
| Factory and logistics databases, questions, v1/v2 training data, v3.1 examples and probe | Generated here (`src/ja_sql/domains.py`, `questions.py`; `scripts/make_data.py`, `make_sft_v2.py`, `make_measure_examples.py`) | this repo (MIT) | ~1 MB | `make data` (deterministic: byte-identical to the runs' files; the databases' contents identical) | `factory-eval`, `logistics-train`, `sft-gold`, `sft-gold-v2` | factory test (117 questions), probe (27), training v1, v2, v3.1 |
| MultiSpider: Spider's questions translated into Japanese by people | Hugging Face [dreamerdeo/multispider](https://huggingface.co/datasets/dreamerdeo/multispider), `dataset/multispider/with_english_value` (database values stay in English) | card says "cc" (unspecified); a commit note says commercial use needs an explicit license; Spider is CC BY-SA 4.0 | 33 MB | `make v3-sources` | `text2sql-sources` | v3 training (Spider train), test (Spider dev) |
| Spider databases (166, train + dev) | Official zip, [yale-lily.github.io/spider](https://yale-lily.github.io/spider) (Google Drive) | CC BY-SA 4.0 | 206 MB zip, 0.9 GB unpacked | `make v3-sources` (the zip); `make test-dbs` unpacks Spider dev's 20, `fetch_inputs.py test-dbs --all` all 166 | – | v3 |
| BIRD dev questions, revision 2025-11-06 (corrected SQL and questions) | Hugging Face [birdsql/bird_sql_dev_20251106](https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106) | CC BY-SA 4.0 | 1 MB | `make v3-sources` | `text2sql-sources` | v3 test (BIRD dev) |
| BIRD train questions | Hugging Face mirror premai-io/birdbench, `train/train.json` | BIRD terms (sources disagree: CC BY-SA 4.0 or CC BY-NC 4.0) | 7 MB | inside our translation (next rows): each row keeps BIRD's English question, SQL and evidence | `text2sql-sources` | translation, v3 training |
| BIRD databases (69 train, 11 dev) | Hugging Face mirror [prem-research/birdbench](https://huggingface.co/datasets/prem-research/birdbench) (`train/train_databases`, `validation/dev_databases`) | as above | 34 GB (dev 1.5 GB) | `make test-dbs`: the 11 dev databases and the manufacturing test's two train databases (1.6 GB); `fetch_inputs.py test-dbs --all`: all of them | – | v3 (training mix, tests) |
| BIRD in Japanese (our machine translation with Qingqiu-MT-9B, database values kept in the original) | the GitHub release [results-2026-12-16b](https://github.com/ronantakizawa/coreweavedemo/releases/tag/results-2026-12-16b) (`bird_ja.zip`, the files `build_mix.py` reads); also on Hugging Face as [ronantakizawa/BIRD-SQL-Japanese](https://huggingface.co/datasets/ronantakizawa/BIRD-SQL-Japanese) (`scripts/publish_hf_dataset.py`) | CC BY-SA 4.0 | 9,428 train + 1,534 dev | `make v3-sources` | `bird-ja`, `translation-bakeoff` | v3 training (BIRD train), tests (BIRD dev, manufacturing) |

Derived datasets, all W&B Artifacts with lineage to the rows above:

| Artifact | What | Built by |
|---|---|---|
| `sft-gold`, `sft-gold-v2` | v1 and v2 training data: 166 tool-calling trajectories on the logistics database | `make_data.py`, `make_sft_v2.py` |
| `sft-mix-v3` | 15,723 trajectories: Spider (human Japanese), BIRD (our Japanese, minus the two held-out manufacturing databases), calendar examples x5 | `build_mix.py` |
| `sft-mix-v3.1` | `sft-mix-v3` + 42 measure-vs-phrasing examples x5: the mix the report's LoRA was trained on | `make_measure_examples.py`, `extend_mix.py` |
| `text2sql-tests-ja` | the v3 test sets: manufacturing (560), Spider dev (981), BIRD dev (1,480) | `build_mix.py` |
| `bird-dev-ja-flagged` | the BIRD dev questions whose translation the checks flagged, as a test of their own (43 of the 46 pass the gold-SQL checks) | `build_flagged_dev.py` |

The test sets and the logged results are also in the GitHub release (`results.zip`), which `make results` uses when
the W&B project isn't readable.

**Models** (served by W&B Inference; nothing is downloaded): `Qwen/Qwen3.8-27B` (the student, fine-tuned with
Serverless SFT) and `openai/gpt-oss-120b` (the large model). The BIRD translation was made with
`WPS-Qingqiu/Qingqiu-MT-9B`, the winner of a bake-off against `ATH-MaaS/Qwen-MT-Lumen` and gpt-oss-120b
(`scripts/score_translations.py`). See each model card for its license. The open-vs-closed comparison also ran
`claude-haiku-5-5` (Claude Haiku 5.5, closed weights), called through Claude Code under Anthropic's terms; the test
questions and their query results went to Anthropic's API.

The demo is non-commercial (an interview). Check these licenses before any commercial use.
