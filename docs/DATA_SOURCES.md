# Data sources

Everything the demo trains or tests on, where it comes from, its license, its size, and how a fresh clone gets it.
The exact versions used are also W&B Artifacts in `ronantakizawa-demo/ja-text2sql` (column "Artifact").

| Data | Source | License | Size | How to get it | Artifact | Used for |
|---|---|---|---|---|---|---|
| Factory and logistics databases, questions, v1/v2 training data, v3.1 examples and probe | Generated here (`src/ja_sql/domains.py`, `questions.py`; `scripts/make_data.py`, `make_sft_v2.py`, `make_measure_examples.py`) | this repo | ~1 MB | `make data` (deterministic: byte-identical to the runs' files; the databases' contents identical) | `sft-gold`, `sft-gold-v2` | factory test (117 questions), probe (27), training v1, v2, v3.1 |
| MultiSpider: Spider's questions translated into Japanese by people | Hugging Face [dreamerdeo/multispider](https://huggingface.co/datasets/dreamerdeo/multispider), `dataset/multispider/with_english_value` (database values stay in English) | card says "cc" (unspecified); a commit note says commercial use needs an explicit license; Spider is CC BY-SA 4.0 | 35 MB | `python scripts/fetch_inputs.py v3-sources` | `text2sql-sources` | v3 training (Spider train), test (Spider dev) |
| Spider databases (166, train + dev) | Official zip, [yale-lily.github.io/spider](https://yale-lily.github.io/spider) (Google Drive) | CC BY-SA 4.0 | 206 MB zip, 853 MB unpacked | `fetch_inputs.py v3-sources` (gdown) | – | v3 |
| BIRD dev questions, revision 2025-11-06 (corrected SQL and questions) | Hugging Face [birdsql/bird_sql_dev_20251106](https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106) | CC BY-SA 4.0 | 1 MB | `fetch_inputs.py v3-sources` | `text2sql-sources` | v3 test (BIRD dev) |
| BIRD train questions | Hugging Face mirror premai-io/birdbench, `train/train.json` | BIRD terms (sources disagree: CC BY-SA 4.0 or CC BY-NC 4.0) | 7 MB | in `text2sql-sources` | `text2sql-sources` | translation, v3 training |
| BIRD databases (69 train, 11 dev) | Hugging Face mirror [prem-research/birdbench](https://huggingface.co/datasets/prem-research/birdbench) (`train/train_databases`, `validation/dev_databases`) | as above | 33 GB | downloaded by `selfhosted/pipeline_v3.sh` | – | v3 (training mix, tests) |
| BIRD in Japanese (our machine translation, Qingqiu-MT-9B, values kept in the original) | Hugging Face [ronantakizawa/BIRD-SQL-Japanese](https://huggingface.co/datasets/ronantakizawa/BIRD-SQL-Japanese) (`selfhosted/translate_questions.py`, `scripts/publish_hf_dataset.py`) | CC BY-SA 4.0 | 9,428 train + 1,534 dev | `fetch_inputs.py v3-sources` (W&B) | `bird-ja`, `translation-bakeoff` | v3 training (BIRD train), tests (BIRD dev, manufacturing) |

Derived datasets, all W&B Artifacts with lineage to the rows above:

| Artifact | What | Built by |
|---|---|---|
| `sft-gold`, `sft-gold-v2` | v1 and v2 training data: 166 tool-calling trajectories on the logistics database | `make_data.py`, `make_sft_v2.py` |
| `sft-mix-v3` | 15,723 trajectories: Spider (human Japanese), BIRD (our Japanese, minus the two held-out manufacturing databases), calendar examples x5 | `build_mix.py` (in `pipeline_v3.sh`) |
| `sft-mix-v3.1` | `sft-mix-v3` + 42 measure-vs-phrasing examples x5 | `make_measure_examples.py`, `extend_mix.py` |
| `text2sql-tests-ja` | the v3 test sets: manufacturing (560), Spider dev (981), BIRD dev (1,480) | `build_mix.py` |

**Models** (Hugging Face, downloaded by the scripts): `Qwen/Qwen3-4B-Instruct-2507` (student base),
`openai/gpt-oss-120b` (large model); for the translation bake-off `WPS-Qingqiu/Qingqiu-MT-9B` and
`ATH-MaaS/Qwen-MT-Lumen`. See each model card for its license.

The demo is non-commercial (an interview). Check these licenses before any commercial use.
