# Japanese analytics assistant on CoreWeave Forge (W&B Weave + W&B Models)

A demo for an invented Japanese manufacturer. Plant managers ask data questions in Japanese
(「2025年度上期の名古屋工場の不良数は？」). A tool-calling agent answers them with SQL, and hands a question to an
analyst when it isn't sure.

The business question: **how many questions can it answer automatically while keeping wrong answers under 1%, what does
that save per month, and what's the cheapest way to run it?**

Everything ran on CoreWeave Forge: every open-model call on W&B Inference, the fine-tuning on Serverless SFT, and the
runs, Artifacts, Report, Automations, saved views and Weave traces, evaluations, Signals and Monitor on W&B. The one closed
model, Claude Haiku 5.5, ran through Claude Code on the same harness, for an open-vs-closed comparison. The W&B Report's section
"CoreWeave tools we used, and where" maps each tool to the code that uses it.

## Results

The [W&B Report](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/A-Japanese-analytics-assistant-that-answers-safely-and-runs-cheaply--VmlldzoxODQyMjc4Mw==)
tells the whole story. Its W&B project is private, so the link opens for project members only; `make report` checks
every number in it from this repo, with no key. The open-model evaluations ran on W&B Inference on Dec 12, 2026:
10,560 questions × 3 samples, $87.54 at list prices. A [Japanese version of the report](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/%E5%AE%89%E5%85%A8%E3%81%AB%E7%AD%94%E3%81%88%E3%80%81%E4%BD%8E%E3%82%B3%E3%82%B9%E3%83%88%E3%81%A7%E5%8B%95%E3%81%8F%E6%97%A5%E6%9C%AC%E8%AA%9E%E3%83%87%E3%83%BC%E3%82%BF%E5%88%86%E6%9E%90%E3%82%A2%E3%82%B7%E3%82%B9%E3%82%BF%E3%83%B3%E3%83%88--VmlldzoxODQ0NzMxMw==)
is built by the same code with the same checks, its text and figure labels from `report_ja.json`
(`build_deck_report.py --lang ja`).

- **Deploy gpt-oss-120b + glossary + 年度 guardrail:** 98.6% of 117 held-out factory questions answered automatically
  and correctly (98.3–99.1% over 3 runs), 1 wrong answer in 351, 1.1% to an analyst, $0.00082 a question.
- **The fine-tuned Qwen3.8-27B ties it on accuracy** (97.7% vs 98.6%, p = 0.58) but automates less (88.0%), at 10×
  the price per question. Fine-tuning takes the untrained 27B from 86.0% and no safe automation to 88.0% answered
  automatically and correctly.
- **On databases never seen in training** (lenient scoring), the fine-tuned 27B is ahead of gpt-oss-120b on Spider
  (76.0% vs 69.2%) and level on BIRD (53.2% vs 51.6%) and manufacturing (53.8% vs 50.7%). Fine-tuning adds 7 to 19
  points on each.
- **The glossary is the biggest lever:** gpt-oss-120b goes from 82.1% to 99.1% accuracy with it, Claude Haiku 5.5
  from 65.8% to 84.6% (answer contained); without it both read 「2024年度」 as the calendar year.
- **A closed model on the same harness,** Claude Haiku 5.5 through Claude Code: 80.1% on the factory test with the
  answer contained (2.8% with exact columns: it adds columns) and 24.5% automated safely, behind both open
  configurations on every test set (p < 0.0001). The SQL its answers state is right 95.1% of the time, but it checks
  its work after answering and the harness scores the last query that returned rows. 3,532 questions × 3 samples,
  $19.29 at Anthropic's list prices.

The Japanese translation of BIRD made for the training data is public:
[ronantakizawa/BIRD-SQL-Japanese](https://huggingface.co/datasets/ronantakizawa/BIRD-SQL-Japanese).

## Quick start: check the report's numbers (no keys, about 5 minutes)

Needs [uv](https://docs.astral.sh/uv/) and make.

```bash
git clone https://github.com/ronantakizawa/coreweavedemo && cd coreweavedemo
make setup     # .venv with Python 3.12 and the exact package versions (requirements.lock)
make results   # the logged results and test sets: from the GitHub release, checked against their SHA-256
make test      # rebuilds the synthetic data (identical to the runs') and runs the offline tests
make report    # recomputes every number the W&B Report states from those results and checks it against its text
```

`make results` downloads from the release
[results-2026-12-12](https://github.com/ronantakizawa/coreweavedemo/releases/tag/results-2026-12-12), or from the W&B
project for an account that can read it. CI runs `make test` on every push (`.github/workflows/offline-tests.yml`).

The console's business-case page also runs without a key: move the volume, analyst cost and wrong-answer limit, and
every configuration's monthly saving updates from the results:

```bash
.venv/bin/python -m streamlit run app/pages/1_Business_case.py --server.address localhost
```

## Commands

| Command | What it does | Needs | Cost |
|---|---|---|---|
| `make setup` | `.venv` with the pinned versions | uv | free |
| `make results` | the logged results into `results/`, the v3 test sets into `data/` | nothing | free |
| `make test` | the synthetic databases, questions and training data (`make data`), then the offline tests | nothing | free |
| `make report` | checks every number in the W&B Report against the logged results | nothing | free |
| `make wandb-data` | logs the datasets to your W&B project (Artifacts, and a Weave Dataset) | `.env` | free |
| `make demo` | the live console on http://localhost:8501 | `.env`, W&B Inference credit | about $0.0008 a question with gpt-oss-120b |
| `scripts/run_eval.py` | one evaluation: a model on a test set, logged to W&B and Weave | `.env`, credit | about $0.10 for the factory test with gpt-oss-120b |
| `scripts/pipeline_coreweave.sh` | every open-model evaluation in the report | `.env`, credit, `make test-dbs` | $87.54 at list prices, several hours |
| `scripts/pipeline_claude_code.sh` | the closed-model comparison: Claude Haiku 5.5 through Claude Code | `claude` signed in, `.env`; `unseen` also `make test-dbs` | your Claude plan's usage (no API key): 3,532 questions, $19.29 at Anthropic's list prices; about 15 min, 2 h more with `unseen` |
| `make v3-sources` | the public inputs of the training mix (about 240 MB) | nothing | free |
| `make test-dbs` | the Spider and BIRD test databases into `~/v3db` (1.7 GB) | nothing | free |
| `scripts/train_sft_serverless.py` | fine-tunes Qwen3.8-27B on Serverless SFT | `.env`, W&B Training credit | about $4.60, 1 h 43 min plus queueing |

## With your own W&B account

```bash
cp .env.example .env     # WANDB_API_KEY, WANDB_ENTITY (your team or username), WANDB_PROJECT
make wandb-data          # once per project: the datasets your runs will record as their inputs
```

Everything is billed to your account. The code's web links default to CoreWeave Forge; on wandb.ai, set
`WANDB_APP_URL=https://wandb.ai` in `.env`.

- **An evaluation:** `.venv/bin/python scripts/run_eval.py --models gpt-oss-120b --glossary --limit 5` (5 factory
  questions, 3 samples each). Drop `--limit` for all 117. Each run logs a W&B run (config, metrics, the per-question
  table, the results file as an Artifact) and a Weave evaluation with every trace. Models are the presets in
  `src/ja_sql/models.py`.
- **The console:** `make demo`. It starts on gpt-oss-120b (`CONSOLE_MODEL` in `.env`). The report's fine-tuned LoRA is
  in the author's private project; your own LoRA is the `trained` model once `TRAINED_MODEL` is set (next section).
  It shows each question's tool calls, the SQL and its result, how many of the 3 samples agreed, the 年度 guardrail's
  verdict, whether it answered or handed the question to an analyst, cost, latency and a link to the Weave trace.
  👍/👎 writes feedback onto that trace. Questions and SQL ready for a demo, with their right answers:
  [docs/DEMO_QUERIES.md](docs/DEMO_QUERIES.md).
- **Signals and the Monitor:** `.venv/bin/python scripts/setup_monitors.py` creates 3 Signals on the agent's turns
  (likely-wrong, escalated, response-quality: Weave's Agents view, Signals tab) and a Weave Monitor on its answers,
  each an LLM judge on W&B Inference (about $0.0005 a verdict); its docstring explains each threshold.
  `scripts/simulate_traffic.py` sends production questions, as the console does, and `scripts/signals_check.py`
  checks the signals' verdicts against the truth (results/signals_check.json).
- **Gates and views:** `scripts/setup_alerts.py` creates the 7 W&B Automations (regression gates on the evaluation
  runs), `scripts/setup_workspaces.py` the 2 saved workspace views.
- **Registry:** `scripts/link_registry.py` links the LoRA (alias `candidate`) into your organization's Model
  registry, and its training data and test sets into the Dataset registry.
- **Every open-model evaluation in the report:** `make test-dbs`, set `V3DB=~/v3db` in `.env`, then
  `FT=trained scripts/pipeline_coreweave.sh` with your own LoRA. It checks each model with one request first, and a
  restart skips what's done.
- **The closed-model comparison:** `scripts/pipeline_claude_code.sh` (add `unseen` for the three unseen databases)
  runs Claude Haiku 5.5 on the same harness, each sample a headless Claude Code session (`claude -p`) with the
  agent's prompt and only its 3 tools, served over MCP. It signs in with your Claude Code login, never an API key, so
  it uses your Claude plan; each session writes the plan's usage to `$TMPDIR/ja-sql-claude-code/plan_usage.json`.
  `scripts/rescore_stated.py` then scores the SQL each answer states, from the Weave traces.

## Rebuild the data and retrain

The training mix comes from public data: Spider's questions in MultiSpider's human Japanese, BIRD in our Japanese
translation, and the fiscal-calendar examples `make data` generates. Rebuilding it reads every Spider and BIRD database
(35 GB).

```bash
make v3-sources
.venv/bin/python scripts/fetch_inputs.py test-dbs --all
.venv/bin/python scripts/build_mix.py --spider-db ~/v3db/spider_data/database --multispider ~/v3src \
    --bird-train-db ~/v3db/bird/train/train_databases --bird-dev-db ~/v3db/bird/validation/dev_databases \
    --bird-ja results/translate --bird-dev-json ~/v3src/dev.json --log
.venv/bin/python scripts/extend_mix.py --base sft-mix-v3:latest --add data/sft_measure_v31.jsonl --repeat 5 \
    --name sft-mix-v3.1 --note "measure-vs-phrasing examples (make_measure_examples.py)"
.venv/bin/python -u scripts/train_sft_serverless.py --name ja-sql-qwen38-27b --data sft-mix-v3.1:latest --no-validate
```

`build_mix.py` writes the mix and the test sets (`data/`, with your database paths) and logs them as Artifacts;
`extend_mix.py` adds v3.1's 42 targeted examples. Training takes the mix by its Artifact name, so W&B links the dataset,
the training run and the LoRA. The LoRA is served by W&B Inference as soon as training ends: set
`TRAINED_MODEL=wandb-artifact:///<entity>/<project>/ja-sql-qwen38-27b:step1` in `.env` and evaluate it as the `trained`
model.

## Repo map

The main paths. [INDEX.md](INDEX.md) lists every file, one line each.

| Path | What it is |
|---|---|
| `src/ja_sql/domains.py`, `db.py`, `questions.py` | The two synthetic Japanese databases (factory: tested only; logistics: training only) and the question templates with gold SQL |
| `src/ja_sql/agent.py` | The tool-calling agent (`list_tables`, `get_schema`, `run_sql`): 3-sample confidence, escalation, Agents-view spans, a `weave.Model` |
| `src/ja_sql/calendar_guard.py`, `wareki.py` | The 年度 guardrail: the period the question names vs the date range the SQL covers; also a Weave scorer. Era years (令和7年, 平成31年, R7年度) become Western years before the model and the guardrail read them |
| `src/ja_sql/scorers.py`, `stats.py`, `business.py` | Execution accuracy and the other scorers; Wilson intervals and McNemar's test; safe automation, wrong answers and the monthly saving |
| `src/ja_sql/sqlcheck.py` | Read-only SQL execution: an authorizer, a timeout, result comparison |
| `src/ja_sql/models.py`, `prices.json` | Model presets (W&B Inference, and Claude Haiku 5.5 through Claude Code) and their list prices |
| `app/` | The live console and its business-case page (Streamlit) |
| `scripts/make_data.py`, `make_sft_v2.py`, `make_measure_examples.py`, `build_mix.py`, `extend_mix.py`, `build_flagged_dev.py` | The data: synthetic databases and training data, the v3 mix and test sets, v3.1's examples |
| `scripts/fetch_inputs.py`, `log_data.py`, `log_results.py` | Getting the data and results, and versioning them as W&B Artifacts |
| `scripts/run_eval.py`, `pipeline_coreweave.sh`, `rescore_lenient.py`, `rescore_grounded.py`, `compare.py`, `flagged_dev_report.py` | Evaluations on W&B Inference, lenient re-scoring, grounding re-scored from the Weave traces, paired tests |
| `src/ja_sql/claude_code_agent.py`, `scripts/pipeline_claude_code.sh`, `rescore_stated.py` | The closed-model comparison: Claude Haiku 5.5 as headless Claude Code sessions with our prompt and tools; its answers' stated SQL re-scored |
| `scripts/train_sft_serverless.py` | Fine-tuning on Serverless SFT (OpenPipe ART) |
| `scripts/setup_monitors.py`, `simulate_traffic.py`, `signals_check.py`, `setup_alerts.py`, `setup_workspaces.py`, `link_registry.py` | Signals and the Monitor, production traffic and the signals checked against the truth, Automations, saved views, Registry |
| `scripts/mcp_loop.py`, `.mcp.json` | The W&B MCP server loop, rehearsed on the report's runs (`docs/mcp_loop_output.txt`) |
| `scripts/build_deck_report.py`, `report_figures.py` | The W&B Report and its figures (W&B custom charts over logged tables) |
| `scripts/score_translations.py`, `publish_hf_dataset.py`, `annotate_bird_ja.py` | The translation bake-off's scores, and BIRD-SQL-Japanese on Hugging Face |
| `tests/` | Offline tests: no key, no network |
| `docs/DATA_SOURCES.md` | Every data source, its license and size |

## Data and licenses

The code is MIT licensed ([LICENSE](LICENSE)). The factory and logistics data are synthetic; the other datasets are
public benchmarks under their own licenses, listed with their sources in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
Our BIRD translation is CC BY-SA 4.0, like BIRD.

## Safety notes

- **SQL comes from model output**, so it runs on a read-only connection: an authorizer denies anything but reads, and
  a timeout stops runaway queries.
- **No personal or company data:** the factory and logistics data are synthetic, and the other datasets are public
  benchmarks.
- **The only server is the console** (`make demo`), and it listens on localhost only.
