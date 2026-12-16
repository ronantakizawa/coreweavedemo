# Index

The most important files first, in the order the project runs; then every file in the repository, one line each. The
[README](README.md) says how to run things and what they cost; [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) says
where the data comes from.

## The most important files

**What it is and how to run it**

1. [README.md](README.md): what the project is, its results, and the commands with what each costs.
2. [Makefile](Makefile): the commands (`make setup`, `make test`, `make report`, `make demo`, ...); `make help`
   describes each.

**The agent**

3. [src/ja_sql/agent.py](src/ja_sql/agent.py): the agent: the system prompt with the glossary (`GLOSSARY`, six
   business-calendar rules), its three read-only SQL tools (`list_tables`, `get_schema`, `run_sql`), the 3-sample
   vote, and answer or escalate.
4. [src/ja_sql/calendar_guard.py](src/ja_sql/calendar_guard.py): the 年度 guardrail: the SQL's date range against the
   period the question names, checked before an answer goes out; also a Weave Scorer.

**Training**

5. [scripts/build_mix.py](scripts/build_mix.py): the training data: Spider and BIRD questions in Japanese, as agent
   conversations, and the test sets on databases kept out of training.
6. [scripts/train_sft_serverless.py](scripts/train_sft_serverless.py): fine-tunes Qwen3.8-27B on CoreWeave
   Serverless SFT; W&B Inference then serves the LoRA by its Artifact name.

**Evaluation**

7. [scripts/run_eval.py](scripts/run_eval.py): evaluates a configuration (a Weave evaluation, a W&B run and
   per-question records) and turns it into business measures: safe automation, wrong answers, escalation, the
   monthly saving.
8. [src/ja_sql/scorers.py](src/ja_sql/scorers.py): the Weave scorers: execution accuracy with failure types,
   grounded numbers, efficiency, an LLM judge.

**The report**

9. [scripts/build_deck_report.py](scripts/build_deck_report.py): the W&B Report the demo is presented from, in
   English and in Japanese (`--lang ja`, its text in [report_ja.json](report_ja.json)), and `check()`, which
   recomputes every number the report states from the logged results.

**The live demo and its monitoring**

10. [app/console.py](app/console.py): the live console (`make demo`): ask a question in Japanese and watch the
    agent's tool calls, its confidence, the guardrail and the decision; each question is traced in Weave.
11. [docs/DEMO_QUERIES.md](docs/DEMO_QUERIES.md): questions ready for the demo, with their SQL and right answers.
12. [scripts/setup_monitors.py](scripts/setup_monitors.py): the Signals on the agent's turns and the Monitor on its
    answers, each judged by an LLM on W&B Inference; the thresholds and why.

## Top level

| File | What it is |
|---|---|
| [README.md](README.md) | What the project is, its results, how to run it and what each command costs |
| [INDEX.md](INDEX.md) | This file |
| [Makefile](Makefile) | The commands: `setup`, `data`, `test`, `results`, `report`, `demo`, `wandb-data`, `v3-sources`, `test-dbs` (`make help` describes each) |
| [requirements.txt](requirements.txt) | The direct dependencies, with what each is for |
| [requirements.lock](requirements.lock) | Exact versions of every dependency: `uv pip install -r requirements.lock` |
| [.env.example](.env.example) | Template for `.env`: your W&B key, entity and project, and the console's default model |
| [.mcp.json](.mcp.json) | The W&B MCP server for Claude Code; the key comes from `WANDB_API_KEY` in the environment |
| [prices.json](prices.json) | W&B Inference list prices (USD per 1M tokens) for the report's models and the Monitor's judge |
| [prices_gpu.json](prices_gpu.json) | GPU prices with their sources and dates (CoreWeave's single-GPU inference prices, cards on sale in Japan and the US) and the two models' weight sizes, for the report's own-GPU comparison |
| [report_ja.json](report_ja.json) | The Japanese report's title, text and figure labels, each keyed by the English the code writes (`build_deck_report.py --lang ja`) |
| [business_assumptions.json](business_assumptions.json) | The business case's defaults: questions a month, analyst time and pay, the cost of a wrong answer, the wrong-answer limit, yen per dollar |
| [LICENSE](LICENSE) | MIT, for the code; the data keeps its own licenses (see `docs/DATA_SOURCES.md`) |
| [.gitignore](.gitignore) | Keeps keys, data, results and W&B's local files out of git |
| [.github/workflows/offline-tests.yml](.github/workflows/offline-tests.yml) | CI: installs `requirements.lock`, regenerates the synthetic data and runs the offline tests on every push and pull request |

## `src/ja_sql/`: the library

| File | What it does |
|---|---|
| [\_\_init\_\_.py](src/ja_sql/__init__.py) | The package overview: its modules in workflow order (no code) |
| [domains.py](src/ja_sql/domains.py) | The two synthetic Japanese business domains: the same shape, different vocabulary |
| [db.py](src/ja_sql/db.py) | Builds their SQLite databases, deterministically for a seed (factory: tested only; logistics: training only) |
| [questions.py](src/ja_sql/questions.py) | Templated Japanese questions with gold SQL, split by query key so no query appears in two splits |
| [agent.py](src/ja_sql/agent.py) | The tool-calling agent (`list_tables`, `get_schema`, `run_sql`), the 3-sample vote, answer or escalate, the guarded answer and `SqlAgent` (a `weave.Model`) |
| [claude_code_agent.py](src/ja_sql/claude_code_agent.py) | The same agent episode for Claude Haiku 5.5: a headless Claude Code session (`claude -p`) with our prompt, and our 3 tools served over MCP by this module |
| [sqlcheck.py](src/ja_sql/sqlcheck.py) | Runs SQL read-only with a timeout, and compares result sets (execution accuracy) |
| [calendar_guard.py](src/ja_sql/calendar_guard.py) | The 年度 guardrail: the SQL's date range against the period the question names; also a Weave scorer |
| [wareki.py](src/ja_sql/wareki.py) | Era years (和暦: 令和7年, 平成31年, R7年度, 令和元年) to Western years, before the model and in the guardrail |
| [scorers.py](src/ja_sql/scorers.py) | Weave scorers: execution accuracy with failure types, grounding, efficiency, an LLM judge |
| [models.py](src/ja_sql/models.py) | Model presets (W&B Inference, and Claude Haiku 5.5 through Claude Code) and their per-token prices; edit model IDs here when the catalogue changes |
| [business.py](src/ja_sql/business.py) | Per-question records to business measures: safe automation, wrong answers, escalation, monthly value in yen |
| [stats.py](src/ja_sql/stats.py) | Wilson intervals, McNemar's exact test, a paired bootstrap |

## `scripts/`

**Data**

| File | What it does |
|---|---|
| [make_data.py](scripts/make_data.py) | Builds the synthetic databases and question splits; offline, no keys |
| [make_sft_v2.py](scripts/make_sft_v2.py) | Training data v2: the same 166 logistics questions, changed only where an earlier fine-tune failed on the factory test |
| [build_mix.py](scripts/build_mix.py) | The v3 training mix (Spider and BIRD questions in Japanese, as agent conversations) and three test sets on databases kept out of training (one exception, explained in the file) |
| [make_measure_examples.py](scripts/make_measure_examples.py) | v3.1's targeted examples: the measure a question names decides the table, not its phrasing |
| [extend_mix.py](scripts/extend_mix.py) | A new version of a mix: an existing mix Artifact plus extra examples, repeated N times, then shuffled |
| [build_flagged_dev.py](scripts/build_flagged_dev.py) | The 46 BIRD dev questions whose translation is flagged, as a test set of their own |
| [fetch_inputs.py](scripts/fetch_inputs.py) | What a fresh clone needs: the logged results (from W&B or the GitHub release), the mix's sources and the test databases |
| [log_data.py](scripts/log_data.py) | Versions the data as W&B Artifacts and publishes the evaluation set as a Weave Dataset |

**Training**

| File | What it does |
|---|---|
| [train_sft_serverless.py](scripts/train_sft_serverless.py) | Fine-tunes Qwen3.8-27B on Serverless SFT through OpenPipe ART; W&B Inference serves the LoRA as soon as the job ends |

**Evaluation**

| File | What it does |
|---|---|
| [run_eval.py](scripts/run_eval.py) | Evaluates agent configurations in business terms: a Weave evaluation, a W&B run and per-question records for each |
| [pipeline_coreweave.sh](scripts/pipeline_coreweave.sh) | Every open-model evaluation behind the report, on W&B Inference; resumable |
| [pipeline_claude_code.sh](scripts/pipeline_claude_code.sh) | The closed-model comparison: Claude Haiku 5.5 through Claude Code with the same prompt and tools, on your Claude plan (no API key); resumable |
| [rescore_lenient.py](scripts/rescore_lenient.py) | Re-scores results leniently: an answer is correct when its rows contain the gold rows |
| [rescore_stated.py](scripts/rescore_stated.py) | Scores each of Haiku's samples by the SQL its answer states, against its last query (the one the evaluation scored), from the Weave traces |
| [rescore_grounded.py](scripts/rescore_grounded.py) | Re-scores whether answers are grounded (every number an answer states is in its query result), with the scorer's date fix, from the evaluations' Weave traces |
| [compare.py](scripts/compare.py) | Paired comparison of two result files on the same questions: McNemar's exact test and a paired bootstrap |
| [flagged_dev_report.py](scripts/flagged_dev_report.py) | Accuracy on BIRD-SQL-Japanese dev, clean vs flagged questions, for the report's three models |
| [log_results.py](scripts/log_results.py) | Logs `results/` as the next version of the Artifact `pipeline-results` (what `make results` downloads) |

**Monitoring and the demo's W&B setup**

| File | What it does |
|---|---|
| [setup_monitors.py](scripts/setup_monitors.py) | The Signals on the agent's turns and the Weave Monitor on its answers, each judged by an LLM on W&B Inference; the thresholds and why |
| [signals_check.py](scripts/signals_check.py) | The Signals on simulated traffic checked against the truth (the answer key, the agent's escalation flag); results/signals_check.json |
| [simulate_traffic.py](scripts/simulate_traffic.py) | Sends simulated production questions through the agent, traced for the Agents view |
| [setup_alerts.py](scripts/setup_alerts.py) | W&B Automations: regression gates on the evaluation runs, each with a prompt for ARIA |
| [setup_workspaces.py](scripts/setup_workspaces.py) | The demo's saved workspace views: the deploy decision, and training the fine-tuned model |
| [link_registry.py](scripts/link_registry.py) | Links the LoRA (alias `candidate`) and its training and test data into the organization's W&B Registry |
| [mcp_loop.py](scripts/mcp_loop.py) | The demo's W&B MCP loop, rehearsed: an engineer's questions, answered with the MCP tool calls an agent makes |

**Report**

| File | What it does |
|---|---|
| [build_deck_report.py](scripts/build_deck_report.py) | Builds and publishes the W&B Report the demo is presented from; `--dry-run` only checks its numbers; a publish stops if the live report was edited in W&B since the last one from here (`--overwrite-live-edits` to override) |
| [report_figures.py](scripts/report_figures.py) | The report's figures, drawn by W&B as custom charts over logged tables |
| [report_i18n.py](scripts/report_i18n.py) | The Japanese report's translations: looks each text and figure label up in report_ja.json and holds it to its English (numbers, URLs, link places, bold that renders) |

**Translation and the Hugging Face dataset**

| File | What it does |
|---|---|
| [score_translations.py](scripts/score_translations.py) | Scores the translation bake-off (COMET, chrF) against MultiSpider's human Japanese and picks the winner |
| [publish_hf_dataset.py](scripts/publish_hf_dataset.py) | Publishes BIRD-SQL-Japanese to Hugging Face, with a dataset card written from the measured numbers |
| [annotate_bird_ja.py](scripts/annotate_bird_ja.py) | The dataset's v1.1: two columns that say what each question's value and number checks found |

**Shared**

| File | What it does |
|---|---|
| [\_common.py](scripts/_common.py) | Setup every script shares: import path, `.env`, project names, JSONL helpers, Artifact lineage |

## `app/`: the demo

| File | What it does |
|---|---|
| [console.py](app/console.py) | The live console (`make demo`): ask a question, watch the agent's tool calls, see its confidence, the guardrail and the decision |
| [pages/1_Business_case.py](app/pages/1_Business_case.py) | The CFO's what-if page: move the business assumptions and see each configuration's monthly saving |

## `tests/`: offline, no key or network needed

| File | What it checks |
|---|---|
| [test_agent.py](tests/test_agent.py) | The 年度 guardrail, voting, retries, Weave paths and pricing |
| [test_wareki.py](tests/test_wareki.py) | Era years to Western years, and the guardrail on era questions |
| [test_console.py](tests/test_console.py) | The Streamlit console, with a fake model |
| [test_business_page.py](tests/test_business_page.py) | The business-case page, on the evaluations in `results/` |
| [test_scorers.py](tests/test_scorers.py) | The grounding scorer: every number an answer states comes from its query result, and the dates it writes out are not such numbers |
| [test_monitors.py](tests/test_monitors.py) | The Signals' judge prompts use only the variables Weave fills in for an agent's turn |
| [test_report.py](tests/test_report.py) | The W&B Report and the evidence behind its numbers |
| [test_annotate.py](tests/test_annotate.py) | The BIRD-SQL-Japanese v1.1 annotations |

## `docs/`

| File | What it is |
|---|---|
| [DATA_SOURCES.md](docs/DATA_SOURCES.md) | Every data source: where it comes from, its license and size, and how it's fetched |
| [DEMO_QUERIES.md](docs/DEMO_QUERIES.md) | Where the database runs, and questions and SQL ready for a demo, with their right answers |
| [hf/BIRD-SQL-Japanese/README.md](docs/hf/BIRD-SQL-Japanese/README.md) | The dataset card published to Hugging Face |
| [mcp_loop_output.txt](docs/mcp_loop_output.txt) | A recorded run of `scripts/mcp_loop.py` |

## Not in git: created when you run things

| Path | Created by |
|---|---|
| `.venv/` | `make setup` |
| `.env` | You: a copy of `.env.example` with your keys |
| `data/` | `make data`: the synthetic databases, splits and training data. `make results` adds the test sets |
| `results/` | `make results`: the evaluation results the report check and the business page read |
| `wandb/`, `artifacts/` | W&B's local run files and downloaded Artifacts |
| `~/v3src`, `~/v3db` (outside the repo) | `make v3-sources` and `make test-dbs`: the training mix's sources and the test databases |
