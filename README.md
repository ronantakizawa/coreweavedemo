# Japanese analytics assistant: W&B Weave + W&B Models on CoreWeave Forge

A demo for an invented Japanese manufacturer. Plant managers ask data questions in Japanese
(「2025年度上期の名古屋工場の不良数は？」). A tool-calling agent answers them with SQL, and hands a question to an
analyst when it isn't sure.

The business question: **how many questions can it answer automatically while keeping wrong answers under 1%, what does
that save per month, and what's the cheapest way to run it?**

- **Weave:**
  - Traces of every call, tool call and error, plus the Agents view.
  - Evaluations with custom scorers: execution accuracy, the 年度 guardrail, grounding and an LLM judge.
  - Business measures: safe automation, wrong answers, escalation and cost.
  - Monitors: the guardrail scores every call; a Weave monitor's LLM judge (W&B Inference) scores every
    production answer; W&B Automations gate the evaluations.
- **W&B Models:**
  - LoRA fine-tuning: Qwen3.8-27B on CoreWeave Serverless SFT (the reported model); earlier, 4B students on a rented
    GPU, with MFU and GPU telemetry.
  - Run comparisons backed by paired tests.
  - Datasets and adapters versioned as Artifacts with lineage.
- **How they connect:** evaluation failures -> new training data -> a new adapter -> evaluation -> safety gate -> a
  business decision.
- **Where the results are:** the
  [W&B Report](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/A-Japanese-analytics-assistant-that-answers-safely-and-runs-cheaply--VmlldzoxODQyMjc4Mw==),
  [SUMMARY.md](SUMMARY.md), and `results/report.md` (the full analysis, rebuilt with `make report`). The fine-tuned
  model is on Hugging Face: [ronantakizawa/Qwen3-4B-Japanese-Text2SQL](https://huggingface.co/ronantakizawa/Qwen3-4B-Japanese-Text2SQL).

## What ran, and what didn't

| Piece | Status |
|---|---|
| Agent, Weave traces, Agents view, evaluations, 年度 guardrail, agreement gate | **Ran.** The report's evaluations on W&B Inference (Dec 12); the earlier rounds with vLLM on a rented GPU ([selfhosted/](selfhosted/README.md)). Everything logged to Weave and W&B on Forge |
| Fine-tuning: v1 grid (rank, seeds, checkpointing), v2 data fix, v3 real data, v3.1 targeted fix | **Ran** on one H200 with Transformers and PEFT, logged to W&B |
| Datasets, test sets and adapters as W&B Artifacts with lineage | **Ran** |
| W&B Inference (serverless models) | **Ran** (Dec 12): every evaluation in the W&B Report, the fine-tuned LoRA served by its W&B name (`scripts/pipeline_coreweave.sh`, $87.54 at list prices) |
| Serverless SFT (OpenPipe ART on CoreWeave) | **Ran** (Dec 10): the reported model, a rank-8 LoRA on Qwen3.8-27B (`scripts/train_sft_serverless.py`) |
| Weave monitors (Signals) | **Ran** (Dec 12): `monitor-likely-wrong` (`scripts/setup_monitors.py`), an LLM judge on W&B Inference that scores every production answer (the console's and `simulate_traffic.py`'s, tagged `traffic=production`). Calibrated on 351 labelled answers: 0 false alarms on 329 correct ones, catches 4 of 22 wrong. On 32 simulated questions it flagged one, the planted unanswerable question. Agent Lens tags were created earlier but never scored; a judge monitor on agent turns produced no scores on Forge, so escalation is tracked from the turn attribute instead |
| Closed-model baseline | Skipped |

## Results (2026-12-12, on W&B Inference)

The [W&B Report](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/A-Japanese-analytics-assistant-that-answers-safely-and-runs-cheaply--VmlldzoxODQyMjc4Mw==) is what the demo
is presented from: the story from the agenda to the end, every diagram and chart drawn by W&B from logged tables, and
every number checked against the logged results before it publishes. Every evaluation in it ran on W&B Inference
(`scripts/pipeline_coreweave.sh`: 10,560 questions × 3 samples, $87.54 at list prices); the fine-tuned model was
trained on CoreWeave Serverless SFT.

- **Deploy gpt-oss-120b + glossary + 年度 guardrail:** 98.6% of 117 held-out factory questions answered automatically
  and correctly (98.3–99.1% over 3 runs), 1 wrong answer in 351, 1.1% to an analyst, $0.00082 a question.
- **The fine-tuned Qwen3.8-27B ties it on accuracy** (97.7% vs 98.6%, p = 0.58) but automates less (88.0%), at 10×
  the cost per question. Fine-tuning takes the untrained 27B from 86.0% and no safe automation to 97.7% and 88.0%.
- **On databases never seen in training** (lenient scoring): the fine-tuned 27B beats gpt-oss-120b on Spider dev
  (76.0% vs 69.2%, p < 0.0001) and ties on BIRD dev (53.2% vs 51.6%) and manufacturing (53.8% vs 50.7%); fine-tuning
  adds 7 to 19 points on each. One overlap: BIRD dev's formula_1 database (170 of its 1,480 questions) is also in
  Spider's training data (64 examples); without it BIRD dev gives the same answer (+1.5 vs gpt-oss-120b, p = 0.34).
- **The glossary is the biggest lever:** gpt-oss-120b goes from 82.1% to 99.1% accuracy with it.

## Earlier results (2026-12-09: 4B students on a rented GPU)

Run on one rented H200 with vLLM (the Forge account had no inference credits yet), logged to W&B on CoreWeave Forge.
`results/report.md` is the full analysis of every logged run, these included.

- **Deploy gpt-oss-120b + glossary + 年度 guardrail:** 89.7% of 117 held-out questions answered automatically and
  correctly (88.9-90.6% over 3 runs), 0 wrong, 10.3% to an analyst, $0.00075 a question at W&B Inference prices.
- **The glossary is the biggest lever:** 72.6% -> 94.9% accuracy (+22.2 points, McNemar p = 2e-7), mostly on 四半期 and
  年度 questions. Without it, the guardrail is what makes the model usable: 0% -> 53% safe automation.
- **Fine-tuning a 4B student** (LoRA, 9 runs): the first version beat its base model (16.0% -> 31.3%, p = 0.003)
  but 227 of its 351 queries failed on wrong table aliases copied from the training SQL. The data fix (sft-gold-v2:
  varied aliases checked by execution, 35 failed-query recoveries; `make_sft_v2.py`, `pipeline_s2.sh`), one variable
  against the rank-8 student: **33.0% -> 82.6% accuracy** over 3 runs (+50.4 points, p = 4e-16), failed queries
  234 -> 13, 82.6% safe automation with 0 wrong. Rank 8 = rank 32 on the task. The glossary hurts this student
  (57.8%): it was trained without it.
- **Cascade with the fixed student:** student first, gpt-oss-120b + glossary for what it declines, guardrail on:
  **98.0% automated (96.6-99.1%), 0 wrong in 3 replayed runs**, vs 89.7% for gpt-oss alone. It needs the student
  served per token (a W&B Inference LoRA); on a dedicated H200 it pays from ~2,500 questions a month.
- **Real data (v3), tested on databases it never saw** (`build_mix.py`, `pipeline_v3.sh`, `analyze_v3.sh`): the same
  4B student retrained on 15,629 real examples. That's Spider in MultiSpider's human Japanese, BIRD in our Japanese
  translation ([BIRD-SQL-Japanese](https://huggingface.co/datasets/ronantakizawa/BIRD-SQL-Japanese)) and the calendar
  examples. Lenient scoring (`rescore_lenient.py`) counts answers whose result contains the gold result; strict
  execution accuracy rewards the benchmarks' answer format, which only the fine-tune learned.
  - Against its base model: manufacturing 26.3% -> 48.9%, Spider dev 17.4% -> 72.0%, BIRD dev 22.7% -> 46.1%.
  - Against gpt-oss-120b: a tie on manufacturing (50.4%, p = 0.58), +3.2 points on Spider (p = 0.053), -5.3 on BIRD
    (p = 0.0002).
  - Calendar test: 96.6% over 3 runs (v2: 82.6%, gpt-oss: 94.3%).
- **Safety gate: a second opinion** (`agent.answer_agreement`, `gate_report.py`): answer when the student's and
  gpt-oss's queries return the same rows, else when gpt-oss alone is sure.
  - Factory test: **94.3% automated, 0 wrong in all 3 runs** (gpt-oss alone: 89.7%).
  - Unfamiliar real databases: no model, alone or gated, stays under 1% wrong everywhere. Self-consistency alone
    automates nothing there; agreement automates 12-46%, at 0.95-4.8% wrong. So a new database needs its gate tuned on
    the customer's own questions.
- **Targeted fix (v3.1)** (`make_measure_examples.py`, `pipeline_v31.sh`): 42 examples on the logistics training
  database where the measure the question names, not its phrasing, decides the table.
  - Probe of 27 new factory questions in unseen phrasings: 69.1% -> 85.2%.
  - No change on the real databases (all p > 0.4).
  - Alone, within the 1% limit in 2 of 3 factory runs (94.0% and 92.3% automated, 0 wrong). The student-first
    cascade reaches 100% with 0 wrong in those runs.
  - In the third run it repeats the two mistakes, so the agreement gate stays the safety net.
- **Self-hosting gpt-oss-120b doesn't pay:** $0.109 per 1M tokens on an H200 at capacity vs $0.054 on W&B Inference.
  A self-hosted student pays as a cascade tier through the automation it adds (from ~2,500 questions a month on an
  H200), not through cheaper tokens: replacing gpt-oss outright would need ~5.2M questions a month.
- **GPU efficiency:** gradient checkpointing off trains 1.4x as fast (MFU 8.3% -> 11.7%) with the tensor cores no
  busier (NVIDIA DCGM from the GPU host's monitoring: ~14% active either way). The v3 run, with examples grouped by
  length, reached 13.1k tokens/s and MFU 23.5%, with the tensor cores 22% busy. The GPU telemetry and VM logs are
  copied to W&B, with charts in `selfhosted/figures/` ([selfhosted/README.md](selfhosted/README.md)).
- **Operations:** 8 W&B Automations as regression gates (`setup_alerts.py`), 3 saved workspace views
  (`setup_workspaces.py`), the MCP loop rehearsed (`mcp_loop.py`). Demo: [docs/RUNBOOK.md](docs/RUNBOOK.md),
  [docs/QA.md](docs/QA.md), [docs/PRODUCT_FEEDBACK.md](docs/PRODUCT_FEEDBACK.md).

The plan, the experiment matrix and the lessons applied are in [PLAN.md](PLAN.md). **Read [PITFALLS.md](PITFALLS.md) before every run**: it lists mistakes from earlier projects (for example, optimizing MFU rather than GPU utilization) and the rule that prevents each one.

## Reproduce

Four tiers: tier 0 needs a laptop and no keys, tier 2 W&B Inference credits, tier 3 one GPU. Every number in the W&B
Report can be rebuilt at tier 1.

**Tier 0: a laptop, no keys, no GPU (about 5 minutes).**

```bash
git clone https://github.com/ronantakizawa/coreweavedemo && cd coreweavedemo
make setup     # .venv with Python 3.12 and the pinned versions (requirements.lock); needs uv
make test      # rebuilds the synthetic data (identical to the runs' data) and runs the offline tests
```

`make data` rebuilds:
- the factory and logistics databases;
- the 117-question factory test;
- the v1 and v2 training data;
- v3.1's targeted examples and the probe.

It runs offline and is deterministic. CI runs `make test` on every push (`.github/workflows/offline-tests.yml`).

**Tier 1: a laptop with read access to the W&B project (about 5 minutes).**

```bash
cp .env.example .env    # WANDB_API_KEY, WANDB_ENTITY=ronantakizawa-demo, WANDB_PROJECT=ja-text2sql
make report             # fetches the logged results (W&B Artifacts) and rebuilds every number -> results/report.md
```

Any analysis then reruns without a GPU:
- paired tests: `scripts/compare.py`;
- business numbers: `scripts/business_report.py`;
- cascades: `scripts/cascade_report.py`.

The lenient re-scoring (`rescore_lenient.py`) and the gate replay (`gate_report.py`) also run SQL on the Spider and BIRD
test databases. Copy those, or download them as the GPU pipelines do ([selfhosted/README.md](selfhosted/README.md)),
and set `V3DB`.

**Tier 2: W&B Inference credits: every evaluation in the W&B Report.** `V3DB=<test databases> scripts/pipeline_coreweave.sh`
re-runs them all on W&B Inference ($87.54 at list prices, several hours; restarted, it skips what's done). See "Run on
W&B Inference" below.

**Tier 3: one GPU: the earlier self-hosted rounds.** The 4B students, the BIRD translation and the serving benchmarks
ran on a rented GPU; their pipelines, costs, requirements and commands are in [selfhosted/README.md](selfhosted/README.md).

## Requirements

- **Software:** Python 3.12 and [uv](https://docs.astral.sh/uv/). Pinned versions:
  - `requirements.lock`: analysis, evaluation and the console;
  - the GPU environments (training, vLLM): [selfhosted/README.md](selfhosted/README.md).
- **Accounts:**
  - W&B on CoreWeave Forge, for logging and for tiers 1 to 3. `.env.example` lists the variables.
  - Hugging Face downloads are public; no token is needed.
  - W&B Inference credits for tier 2; a Linux GPU machine for tier 3 ([selfhosted/README.md](selfhosted/README.md)).
- **Data:** every source is public, with licenses listed in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md). The exact
  versions used are W&B Artifacts.
- **Prices:**
  - `prices.json`: Forge pricing-page rates, checked 2026-12-08. `PRICES_JSON` in `.env` overrides it.
  - Cost numbers are versioned with the code.

## Setup details

```bash
make setup                                    # = uv venv -p 3.12 .venv; uv pip install -r requirements.lock
cp .env.example .env                          # fill in WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT
make test                                     # = make data (databases, splits, training data) + the offline tests
python scripts/log_data.py                    # W&B dataset artifacts + Weave dataset (a new project only)
```

## Run on W&B Inference (the report's evaluations)

Every evaluation in the W&B Report ran on W&B Inference on Dec 12, with one command:

```bash
V3DB=~/v3db caffeinate -i scripts/pipeline_coreweave.sh > results/logs/coreweave.log 2>&1
```

It checks every model first, runs 6 questions at a time (W&B Inference allows 20 requests in flight per user and
model; 3 samples a question), skips finished runs when restarted, then re-scores, tests and logs everything to W&B.
The individual steps, and the experiments of the original plan, use the same scripts with W&B Inference presets:

```bash
# 1. Smoke test each model (5 questions, 3 samples each) before any full run
python scripts/run_eval.py --models deepseek-v4.1-flash,qwen3.6-35b-a3b --limit 5

# 2. Baselines on the held-out factory set (3 samples per question = confidence)
python scripts/run_eval.py --models deepseek-v4.1-flash                       # B1 large model
python scripts/run_eval.py --models deepseek-v4.1-flash --glossary --trials 3 # B2 large model + prompt fix
python scripts/run_eval.py --models glm-5.3,gpt-oss-120b --glossary           # B3 other large open models (add `closed` with CLOSED_MODEL set)
python scripts/run_eval.py --models qwen3.6-35b-a3b --glossary --trials 3     # B4 cheap student, no training
python scripts/run_eval.py --models qwen3.6-35b-a3b --trials 3                # B4b same, no glossary: the pre-training reference for S1-S3

# 3. Distillation data: keep only teacher runs whose SQL is verified correct
python scripts/build_distill.py --teacher deepseek-v4.1-flash

# 4. Simulated production traffic with escalation (create the Signals first, PLAN.md §6)
python scripts/simulate_traffic.py --model deepseek-v4.1-flash --glossary --n 60

# 5. Wrong and escalated turns -> training data (artifact lineage)
python scripts/mine_failures.py

# 6. Train the cheap student on managed GPUs (one variable per run); smoke-test the platform first
python scripts/train_sft_serverless.py --name ja-sql-smoke --data sft-gold:latest --max-steps 2
python scripts/train_sft_serverless.py --name ja-sql-s1 --data sft-gold:latest
python scripts/train_sft_serverless.py --name ja-sql-s2 --data sft-distill-deepseek-v4.1-flash:latest
python scripts/train_sft_serverless.py --name ja-sql-s3 --data sft-gold-plus-mined:latest

# 7. Evaluate the best student, then decide in business terms
TRAINED_MODEL=wandb-artifact:///<team>/ja-text2sql/ja-sql-s2:step<N> \
  python scripts/run_eval.py --models trained --trials 3
python scripts/business_report.py results/*_t0.jsonl --log
python scripts/business_report.py results/*_t0.jsonl --volume 500 --max-wrong 0.02   # sensitivity
python scripts/compare.py results/qwen3.6-35b-a3b-n3_t0.jsonl results/trained-n3_t0.jsonl   # B4b vs student: training is the only change

# 7b. Cascade: student first, large model for what it declines (replayed, no extra API calls)
python scripts/cascade_report.py --student results/trained-n3_t0.jsonl \
  --large results/deepseek-v4.1-flash-glossary-n3_t0.jsonl --log
# optional: the cascade live, as production traffic
python scripts/simulate_traffic.py --model trained --fallback deepseek-v4.1-flash --glossary --n 60

# 8. Check the LLM-judge Signal against ground truth (precision / recall)
python scripts/run_eval.py --models deepseek-v4.1-flash --glossary --judge gpt-oss-120b

# 9. Why the student's SQL fails: tool errors from its Weave evaluation trace, classified -> results/tool_errors.json
python scripts/tool_errors.py vllm-qwen3-4b-sft-n3-t0 vllm-gpt-oss-120b-glossary-n3-t0

# 10. The W&B Report, updated in place (same report ID). --dry-run checks the text's numbers against results/
#     without saving (--dump F also writes the figures' shapes; preview them with report_figures.py --render F,
#     which needs vl-convert-python). Publishing draws every figure from the results (report_figures.py), logs
#     them as tables to the run report-figures and saves the report; build_report.py writes results/report.md
python scripts/build_deck_report.py --dry-run
python scripts/build_deck_report.py
python scripts/build_report.py

```

## Run on your own GPU (the earlier rounds)

The 4B students, the BIRD translation and the serving benchmarks ran on a rented GPU with vLLM and PEFT. Their
environments, pipelines and commands are in [selfhosted/README.md](selfhosted/README.md); the `vllm-*` presets in
`src/ja_sql/models.py` point at those servers.

## Live console (for the demo)

```bash
make demo                                         # = streamlit run app/console.py, on localhost: http://localhost:8501
CONSOLE_MODEL=gpt-oss-120b make demo              # start on another W&B Inference model
python tests/test_console.py                      # offline check with a fake model (no API calls)
```

It runs on W&B Inference, like the report's evaluations. By default the fine-tuned Qwen3.8-27B answers: its LoRA,
served by its W&B artifact name, with thinking off as in the evaluations. The sidebar switches to gpt-oss-120b, the
untrained 27B or another W&B Inference model, to the cascade (27B → gpt-oss-120b → analyst) or to the agreement gate.
It needs `WANDB_API_KEY` in `.env` and inference credits: a question takes 5 to 10 seconds and costs about $0.008 with
the 27B, $0.0008 with gpt-oss-120b (3 samples). Every question is production traffic for the Weave monitor
(`scripts/setup_monitors.py`): its LLM judge scores the answer within a minute, visible on the trace as
`likely-wrong` next to the guardrail's verdict.

Build a question from English menus (period type, year, plant, metric) or type one in Japanese. For each question the
console shows the agent's tool calls, the final SQL and its result, how many of the 3 samples agreed, the 年度
guardrail's verdict (the period the question means vs the range the SQL covers), whether it answered or handed the
question to an analyst, ground truth for menu-built questions, cost and latency, and a link to the trace in Weave.
👍/👎 writes feedback onto that trace. Each question is also a turn in a Weave conversation, so it shows in the Agents
view. Choose one model, the cascade (student → large model → analyst) or the agreement gate in the sidebar.

The **Business case** page (sidebar) is the CFO's what-if: move the volume, analyst time and cost, the cost of a wrong
answer and the accepted wrong-answer rate, and every configuration's monthly saving and the recommendation update
from the factory-test evaluations on W&B Inference (`python tests/test_business_page.py` checks it).

## Layout

| Path | What it is |
|---|---|
| `src/ja_sql/domains.py`, `db.py` | Two synthetic Japanese databases: factory (customer, eval only) and logistics (training only) |
| `src/ja_sql/questions.py` | Question templates with gold SQL in 7 categories (年度, 暦年, 令和, 上期/下期, 四半期, 率, top-k). Splits are made by query key |
| `src/ja_sql/sqlcheck.py` | Read-only SQL execution: SQLite authorizer, timeout, result-set comparison that ignores column order |
| `src/ja_sql/agent.py` | Tool-calling agent (`list_tables`, `get_schema`, `run_sql`), Agents-view spans, 3-sample confidence, escalation with the guardrail (`decide`, `answer_with_policy`), live cascade (`answer_cascade`), the Weave guardrail pattern (`guarded_answer`), `SqlAgent` Weave Model |
| `src/ja_sql/calendar_guard.py` | 年度 guardrail: expected period from the question, date bounds from the SQL, verdict ok / mismatch / unverifiable; `CalendarGuardrail` Weave scorer. Reads each bound's operator (a month bound on full dates drops that month); checks only one period named in the question. No false alarms on the 390 gold queries |
| `src/ja_sql/business.py`, `business_assumptions.json` | Policy curve (safe automation vs wrong answers) with the guardrail applied, threshold choice, monthly value in yen, guardrail effect (prevented / false alarms / missed), cascade replay |
| `src/ja_sql/scorers.py` | Execution accuracy with failure types, answer grounding, efficiency, LLM judge |
| `src/ja_sql/stats.py` | Wilson intervals, McNemar exact test, paired bootstrap |
| `src/ja_sql/serving.py` | Serving cost from measured throughput: capacity at a latency SLO, self-hosted vs serverless $ per 1M tokens, break-even volume (the GPU price: `selfhosted/gpu_prices.json`) |
| `src/ja_sql/models.py` | Model presets: W&B Inference (the fine-tuned LoRA by its W&B name; thinking off for Qwen3.8), a closed model, a trained checkpoint, the self-hosted `vllm-*` servers |
| `Makefile` | `make setup / data / test / results / report / v3-sources`: one command per reproduction step |
| `scripts/fetch_inputs.py` | Logged results and the exact v3 inputs from W&B Artifacts, and the official Spider databases |
| `scripts/build_mix.py`, `make_measure_examples.py`, `extend_mix.py` | v3 real-data mix and test sets; v3.1 targeted examples and probe |
| `scripts/rescore_lenient.py`, `gate_report.py` | Lenient scoring, the safety-gate replay (the v3 and v3.1 analyses that run them: `selfhosted/analyze_v3.sh`, `analyze_v31.sh`) |
| `docs/DATA_SOURCES.md` | Every data source, its license and size |
| `scripts/` | Data, logging, evaluation (the report's, on W&B Inference: `pipeline_coreweave.sh`), the production monitor (`setup_monitors.py`), distillation data (`build_distill.py`), traffic simulation, failure mining, Serverless SFT (`train_sft_serverless.py`), business table (`business_report.py`), cascade (`cascade_report.py`), W&B Report (`build_deck_report.py`), full analysis (`build_report.py`), paired comparison, SQL failure analysis (`tool_errors.py`), alerts (`setup_alerts.py`), saved views (`setup_workspaces.py`), MCP loop (`mcp_loop.py`), student data fix (`make_sft_v2.py`) |
| `selfhosted/` | Everything for the rented GPU VM of the earlier rounds, listed in [selfhosted/README.md](selfhosted/README.md): vLLM serving (`serve_vllm.sh`, `serve_qwen38.sh`), the first run of the report's evaluations (`eval_qwen38_vm.sh`), the VM pipelines (`pipeline_*.sh`) and their analyses, own-GPU training (`train_sft_local.py`), the serving benchmark (`bench_serving.py`), the BIRD translation (`translate_questions.py`), the VM demo launcher (`demo.sh`, `demo_up.sh`), the unattended-GPU watcher (`watch_vm.sh`), GPU telemetry, charts and price (`export_gpu_telemetry.py`, `make_gpu_figures.py`, `figures/`, `gpu_prices.json`), the GPU requirements files |

## Safety notes

- **SQL comes from model output**, so it runs against a read-only connection. An authorizer denies anything except reads, and a timeout stops runaway queries.
- **No personal or company data:** the factory and logistics data are synthetic, and the other datasets are public benchmarks (docs/DATA_SOURCES.md).
- **The only server is the demo console** (`make demo`), and it listens on localhost only. The optional remote scorer (PLAN.md §6) needs a security review before it's exposed.
