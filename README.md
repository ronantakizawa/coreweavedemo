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
  - Monitors: the guardrail scores every call; Agent Lens tags; W&B Automations.
- **W&B Models:**
  - LoRA fine-tuning of a 4B student, logging config, loss curves, MFU and GPU telemetry.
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
| Agent, Weave traces, Agents view, evaluations, 年度 guardrail, agreement gate | **Ran.** Models self-hosted with vLLM on one H200 (Nebius), everything logged to Weave and W&B on Forge |
| Fine-tuning: v1 grid (rank, seeds, checkpointing), v2 data fix, v3 real data, v3.1 targeted fix | **Ran** on one H200 with Transformers and PEFT, logged to W&B |
| Datasets, test sets and adapters as W&B Artifacts with lineage | **Ran** |
| W&B Inference (serverless models; open vs closed comparison) | Supported in code (`src/ja_sql/models.py` presets) but **not run**: the Forge account had no inference credits (HTTP 402) |
| Serverless SFT (OpenPipe ART on CoreWeave) | Supported (`scripts/train_sft_serverless.py`), **not run** (no credits) |
| Weave Signals / Agent Lens tags (LLM judges) | Created; their judges need inference credits, so they haven't scored traffic yet. The judge was measured offline instead: precision 0.88, recall 0.93 |
| Closed-model baseline | Skipped |

## Results (2026-12-09)

Run on one rented H200 with vLLM (the Forge account had no inference credits yet), logged to W&B on CoreWeave Forge.
The [W&B Report](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/A-Japanese-analytics-assistant-that-answers-safely-and-runs-cheaply--VmlldzoxODQyMjc4Mw==)
is what the demo is presented from: the story from the agenda to the end, every diagram and chart drawn by W&B
from logged tables; `results/report.md` is the full analysis behind it.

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
  busier (NVIDIA DCGM via Nebius monitoring: ~14% active either way). The v3 run, with examples grouped by length,
  reached 13.1k tokens/s and MFU 23.5%, with the tensor cores 22% busy. The Nebius GPU telemetry and VM logs are copied
  to W&B (`export_gpu_telemetry.py`, run `gpu-telemetry-nebius`); deck charts in `docs/figures/` (`make_gpu_figures.py`).
- **Operations:** 8 W&B Automations as regression gates (`setup_alerts.py`), 3 saved workspace views
  (`setup_workspaces.py`), the MCP loop rehearsed (`mcp_loop.py`). Demo: [docs/RUNBOOK.md](docs/RUNBOOK.md),
  [docs/QA.md](docs/QA.md), [docs/PRODUCT_FEEDBACK.md](docs/PRODUCT_FEEDBACK.md).

The plan, the experiment matrix and the lessons applied are in [PLAN.md](PLAN.md). **Read [PITFALLS.md](PITFALLS.md) before every run**: it lists mistakes from earlier projects (for example, optimizing MFU rather than GPU utilization) and the rule that prevents each one.

## Reproduce

Three tiers: tier 0 needs a laptop and no keys, tier 2 needs one GPU. Every number in the W&B Report can be rebuilt at
tier 1.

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
test databases. Copy those, or download them as in tier 2, and set `V3DB`.

**Tier 2: one GPU, the pipelines that produced the results.**

| Pipeline | What it does | GPU time on an H200 | Cost at $5.40/h | Downloads |
|---|---|---|---|---|
| `scripts/train_sft_local.py` (v1 grid, 9 runs) | LoRA rank 8 vs 32 x 3 seeds, checkpointing on/off | ~2 min a run | < $2 | Qwen3-4B (8 GB) |
| `selfhosted/pipeline_selfhosted.sh` | evaluations, distillation data, traffic, cascade, serving benchmark | ~2 h | ~$11 | + gpt-oss-120b (65 GB) |
| `selfhosted/pipeline_s2.sh` | v2: the training-data fix, then evaluations | ~20 min | ~$2 | – |
| `selfhosted/pipeline_translate.sh` | translation-model bake-off, then all of BIRD into Japanese | ~30 min | ~$3 | translation models (46 GB) |
| `selfhosted/pipeline_v3.sh` | v3: databases, real-data mix, training, 13 evaluations | ~2 h (34 min of training) | ~$11 | Spider 0.2 GB, BIRD 33 GB |
| `selfhosted/pipeline_v31.sh` | v3.1: targeted fix, training, evaluations | ~1 h | ~$6 | – |

The GPU-VM code is kept together in `selfhosted/` ([its README](selfhosted/README.md) lists every file and how an
unattended job runs). Each pipeline is a shell script for a fresh Linux GPU machine. It finds the repo from its own
location, fetches its inputs when they're missing (`scripts/fetch_inputs.py`; adapters from W&B), and logs every run
and result to W&B. On a cloud VM, start it under `selfhosted/watch_vm.sh`, which stops the VM through the provider's
API when the job ends, because an idle GPU keeps billing. GPU setup and commands are in "Run on your own GPU" below.

**Tier 3: W&B Inference credits (the serverless path; not run).** See "Run on W&B Inference" below.

## Requirements

- **Software:** Python 3.12 and [uv](https://docs.astral.sh/uv/). Pinned versions:
  - `requirements.lock`: analysis, evaluation and the console;
  - `selfhosted/requirements-local-gpu.txt`: training (PyTorch 2.11 for CUDA 12.8, Transformers, PEFT);
  - `selfhosted/requirements-serve.txt`: vLLM 0.34 (NVIDIA driver >= 580).
- **Accounts:**
  - W&B on CoreWeave Forge, for logging and for tiers 1 to 3. `.env.example` lists the variables.
  - Hugging Face downloads are public; no token is needed.
  - A GPU machine for tier 2. We used Nebius; `selfhosted/watch_vm.sh` needs the Nebius CLI, but the pipelines run on any Linux
    GPU machine.
- **Hardware (tier 2):**
  - **Training:** v3's settings (batch 4, 3,072 tokens, no gradient checkpointing) peak at 110 GB, so they need an
    H200. On an 80 GB GPU use `--batch 2 --grad-accum 2` (about 75 GB) or leave gradient checkpointing on. v1 and v2
    peak at 20–62 GB.
  - **Serving:** gpt-oss-120b (~65 GB) and the 4B student share one H200; alternatively use two GPUs.
  - **Disk:** about 150 GB (models and BIRD databases).
- **Data:** every source is public, with licenses listed in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md). The exact
  versions used are W&B Artifacts.
- **Prices:**
  - `prices.json`: Forge pricing-page rates, checked 2026-12-08. `PRICES_JSON` in `.env` overrides it.
  - `gpu_prices.json`: Nebius H200 on-demand price, checked 2026-12-09.
  - Cost numbers are versioned with the code.

## Setup details

```bash
make setup                                    # = uv venv -p 3.12 .venv; uv pip install -r requirements.lock
cp .env.example .env                          # fill in WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT
make test                                     # = make data (databases, splits, training data) + the offline tests
python scripts/log_data.py                    # W&B dataset artifacts + Weave dataset (a new project only)
```

## Run on W&B Inference (the planned serverless path; not run: no inference credits)

The commands below use W&B Inference presets. They are kept for when credits are available. The results in this repo
come from the self-hosted path in the next section, which uses the same scripts with `vllm-*` presets.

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

# 9. Serving benchmark (each model alone on the GPU): throughput, latency, capacity at an SLO, self-hosted vs
#    serverless $ per 1M tokens -> W&B run serving-bench-<preset> and results/serving_<preset>.json
python scripts/bench_serving.py --preset vllm-gpt-oss-120b
#    the fine-tuned 4B alone: vllm serve Qwen/Qwen3-4B-Instruct-2507 --gpu-memory-utilization 0.85 --enable-lora
#    --max-lora-rank 8 --lora-modules qwen3-4b-sft-v3-1=<adapter> (plus the flags in pipeline_v31.sh), then
python scripts/bench_serving.py --preset vllm-qwen3-4b-sft-v3-1 --levels 1,8,32,64,128,256,512,1024

# 10. Why the student's SQL fails: tool errors from its Weave evaluation trace, classified -> results/tool_errors.json
python scripts/tool_errors.py vllm-qwen3-4b-sft-n3-t0 vllm-gpt-oss-120b-glossary-n3-t0

# 11. The W&B Report, updated in place (same report ID). --dry-run checks the text's numbers against results/
#     without saving (--dump F also writes the figures' shapes; preview them with report_figures.py --render F,
#     which needs vl-convert-python). Publishing draws every figure from the results (report_figures.py), logs
#     them as tables to the run report-figures and saves the report; build_report.py writes results/report.md
python scripts/build_deck_report.py --dry-run
python scripts/build_deck_report.py
python scripts/build_report.py

# 12. Optional, on a GPU: local LoRA with system metrics and MFU
python scripts/train_sft_local.py --lora-r 8
python scripts/train_sft_local.py --lora-r 32
python scripts/train_sft_local.py --lora-r 8 --no-grad-ckpt
```

## Run on your own GPU (what produced the results)

Everything still logs to W&B and Weave; only the model serving and training run on your machine.

```bash
# Fine-tuning env (one GPU): the versions the logged runs used
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install -r selfhosted/requirements-local-gpu.txt
python scripts/train_sft_local.py --show-example                                    # check the rendered format
python scripts/train_sft_local.py --lora-r 8 --no-grad-ckpt --max-steps 3 --eval-steps 3   # smoke test (most memory)
for s in 0 1 2; do python scripts/train_sft_local.py --lora-r 8 --seed $s; python scripts/train_sft_local.py --lora-r 32 --seed $s; done
python scripts/train_sft_local.py --lora-r 8 --no-grad-ckpt --seed 0               # MFU with checkpointing off

# Serving env (its own venv: vLLM pins its own torch; needs NVIDIA driver >= 580)
uv venv -p 3.12 ~/vllm/.venv && VIRTUAL_ENV=~/vllm/.venv uv pip install -r selfhosted/requirements-serve.txt --torch-backend=auto
wandb artifact get <entity>/ja-text2sql/adapter-<best run name>:best --root adapters/best   # the student adapter
ADAPTER_DIR=adapters/best VLLM=~/vllm/.venv/bin/vllm selfhosted/serve_vllm.sh         # gpt-oss-120b :8001, Qwen3-4B + LoRA :8002
PY=.venv/bin/python selfhosted/pipeline_selfhosted.sh   # smoke-gated: evaluations, distillation data, traffic, reports, Report

# Later rounds (each logs its runs, datasets and adapters to W&B; each fetches what it needs when missing)
bash selfhosted/pipeline_s2.sh       # v2: the training-data fix (make_sft_v2.py), then evaluations
bash selfhosted/pipeline_v3.sh       # v3: Spider + BIRD + calendar mix, training, 13 evaluations (~2 h, 33 GB of BIRD databases)
bash selfhosted/pipeline_v31.sh      # v3.1: the measure-vs-phrasing fix (make_measure_examples.py), training, evaluations

# Analysis on any machine with the results (no GPU); lenient scoring and gates need the test databases in $V3DB
V3DB=~/v3db selfhosted/analyze_v3.sh
V3DB=~/v3db selfhosted/analyze_v31.sh
python scripts/build_report.py
```

Overrides: `PY`, `TRAIN_PY`, `VLLM` (the three environments), `SRC` (v3 inputs), `V3DB` (test databases).

The `vllm-*` presets in `src/ja_sql/models.py` point at these servers (override with `VLLM_LARGE_URL`, `VLLM_SMALL_URL`).
On a cloud VM, stop it through the provider's API when the pipeline ends: an idle GPU keeps billing.

## Live console (for the demo)

```bash
streamlit run app/console.py                      # opens http://localhost:8501
CONSOLE_MODEL=deepseek-v4.1-flash streamlit run app/console.py
python tests/test_console.py                      # offline check with a fake model (no API calls)
```

Build a question from English menus (period type, year, plant, metric) or type one in Japanese. For each question the
console shows the agent's tool calls, the final SQL and its result, how many of the 3 samples agreed, the 年度
guardrail's verdict (the period the question means vs the range the SQL covers), whether it answered or handed the
question to an analyst, ground truth for menu-built questions, cost and latency, and a link to the trace in Weave.
👍/👎 writes feedback onto that trace. Each question is also a turn in a Weave conversation, so it shows in the Agents
view. Choose one model or the cascade (student → large model → analyst) in the sidebar.

The **Business case** page (sidebar) is the CFO's what-if: move the volume, analyst time and cost, the cost of a wrong
answer and the accepted wrong-answer rate, and every configuration's monthly saving, the recommendation and
serverless-vs-dedicated-GPU cost update from the logged evaluations (`python tests/test_business_page.py` checks it).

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
| `src/ja_sql/serving.py`, `gpu_prices.json` | Serving cost from measured throughput: capacity at a latency SLO, self-hosted vs serverless $ per 1M tokens, break-even volume |
| `src/ja_sql/models.py` | Model presets (W&B Inference, closed model, trained checkpoint) |
| `Makefile` | `make setup / data / test / results / report / v3-sources`: one command per reproduction step |
| `scripts/fetch_inputs.py` | Logged results and the exact v3 inputs from W&B Artifacts, and the official Spider databases |
| `scripts/build_mix.py`, `make_measure_examples.py`, `extend_mix.py` | v3 real-data mix and test sets; v3.1 targeted examples and probe |
| `scripts/rescore_lenient.py`, `gate_report.py` | Lenient scoring, the safety-gate replay (the v3 and v3.1 analyses that run them: `selfhosted/analyze_v3.sh`, `analyze_v31.sh`) |
| `docs/DATA_SOURCES.md` | Every data source, its license and size |
| `scripts/` | Data, logging, evaluation, distillation data (`build_distill.py`), traffic simulation, failure mining, Serverless SFT (`train_sft_serverless.py`), business table (`business_report.py`), cascade (`cascade_report.py`), W&B Report (`build_deck_report.py`), full analysis (`build_report.py`), local TRL training, paired comparison, serving benchmark (`bench_serving.py`), SQL failure analysis (`tool_errors.py`), alerts (`setup_alerts.py`), saved views (`setup_workspaces.py`), MCP loop (`mcp_loop.py`), student data fix (`make_sft_v2.py`) |
| `selfhosted/` | Everything for our own GPU VM, listed in [selfhosted/README.md](selfhosted/README.md): vLLM serving (`serve_vllm.sh`, `serve_qwen38.sh`), the report's evaluations (`eval_qwen38_vm.sh`), the VM pipelines (`pipeline_*.sh`) and their analyses, the live-demo launcher (`demo.sh`, `demo_up.sh`), the unattended-GPU watcher (`watch_vm.sh`), GPU telemetry and VM logs to W&B (`export_gpu_telemetry.py`, `make_gpu_figures.py`), the GPU requirements files |

## Safety notes

- **SQL comes from model output**, so it runs against a read-only connection. An authorizer denies anything except reads, and a timeout stops runaway queries.
- **No personal or company data:** the factory and logistics data are synthetic, and the other datasets are public benchmarks (docs/DATA_SOURCES.md).
- **No server is started by this repo.** The optional remote scorer (PLAN.md §6) needs a security review before it's exposed.
