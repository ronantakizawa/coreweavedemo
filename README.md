# Japanese analytics assistant: Weave + W&B Models + Serverless SFT

A demo for a Japanese manufacturer (synthetic data). Plant managers ask data questions in Japanese, and an agent answers them from a SQLite database. When it isn't confident, it hands the question to an analyst.

The business question: **how many questions can it answer automatically while keeping wrong answers under 1%, what does that save per month, and what's the cheapest model that gets there?**

- **Weave:** traces the agent, evaluates it (accuracy and business measures: safe automation rate, wrong-answer rate, escalation rate, cost per question) and monitors it with Signals.
- **W&B Inference:** compares large open models, cheap "student" models and a closed model.
- **W&B Artifacts:** version the data. Failed and escalated questions become training data.
- **Serverless SFT** (OpenPipe ART on CoreWeave's managed GPUs): trains a cheap student, tracked in **W&B Models**, to match a large model.
- **年度 guardrail (`calendar_guard.py`):** a rule that checks the SQL's date range matches the period in the question (年度 = April–March, 上期/下期, 四半期, 令和, 暦年). Three samples can all agree on the same misreading of 年度, so the confidence check alone lets those answers through. The rule runs as a Weave guardrail scorer and costs nothing per call.
- **Cascade (`cascade_report.py`):** the cheap student answers first, the large model handles what the student declines, an analyst handles the rest. It answers "how much traffic needs the big model?" and is replayed from two logged evaluations at no extra API cost.
- **W&B Report (`build_report.py`):** a benchmark experiments report with a run set per section, live panels, commentary with the numbers, and PDF/LaTeX export.
- **`business_report.py`:** builds the decision table: monthly saving after AI cost, escalated work and the cost of wrong answers (assumptions in `business_assumptions.json`).

## Results (2026-12-09)

Run on one rented H200 with vLLM (the Forge account had no inference credits yet), logged to W&B on CoreWeave Forge.
The [W&B Report](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/Japanese-analytics-assistant:-benchmark-experiments-report--VmlldzoxODQyMjc4Mw==)
has the panels and the full text; `results/report.md` is its offline copy.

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
    automates nothing there; agreement automates 12-46%, at 0.9-5.2% wrong. So a new database needs its gate tuned on
    the customer's own questions.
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

## Requirements

- **Python 3.12** (ART needs ≥ 3.12).
- **A personal Forge account and API key.** Serverless Inference and Serverless Training are billed to it; set a spending cap.
- **Prices:** `prices.json` holds the Forge pricing-page rates (checked 2026-12-08), so cost numbers are versioned with the code. `PRICES_JSON` in `.env` overrides them. `gpu_prices.json` holds the GPU-hour price used for self-hosted cost (Nebius H200 on-demand, checked 2026-12-09).
- **Compute, by path:**
  - **Main path (W&B Inference + Serverless SFT):** no local GPU.
  - **Own-GPU fine-tuning (`train_sft_local.py`):** one NVIDIA GPU (the logged runs used 1x H200; Qwen3-4B with LoRA
    peaks at about 20 GB). PyTorch built for CUDA 12.8; versions pinned in `requirements-local-gpu.txt`. About 2 minutes per run.
  - **Self-hosted serving (`serve_vllm.sh` + `pipeline_selfhosted.sh`):** GPU memory for gpt-oss-120b (~65 GB) plus the
    4B student (one 141 GB H200, or two GPUs); NVIDIA driver >= 580 (CUDA 13) for vLLM 0.34; about 75 GB of model
    downloads; the full pipeline takes about 2 hours.
- **Data:** generated locally (synthetic, about 1 MB).

## Before the first run

- **Use a personal Forge account and set a spending cap.** Serverless Inference and Serverless Training bill to the account.
- **Check the platform once first** with the official ART SFT example ([ART docs: SFT training](https://art.openpipe.ai/fundamentals/sft-training)) or the ART•E serverless notebook ([art-notebooks](https://github.com/OpenPipe/art-notebooks)). This repo makes the same ART calls, so if the example works and this repo fails, the problem is in this repo.
- **Then run step 1 below with `--limit 5`.** That smoke test runs before any full run.

## Setup

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.lock          # exact versions; requirements.txt lists the direct deps (+ requirements-local-gpu.txt on a GPU machine)
cp .env.example .env                          # fill in WANDB_API_KEY, WANDB_ENTITY
python scripts/make_data.py                   # databases + splits, deterministic
python tests/test_guard_cascade.py            # offline checks: guardrail, cascade, prices (no API calls)
python scripts/log_data.py                    # W&B dataset artifacts + Weave dataset
```

## Run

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

# 10. Why the student's SQL fails: tool errors from its Weave evaluation trace, classified -> results/tool_errors.json
python scripts/tool_errors.py vllm-qwen3-4b-sft-n3-t0 vllm-gpt-oss-120b-glossary-n3-t0

# 11. The W&B Report (run last). It updates the project's report in place (same URL); --dry-run checks it and
#     writes results/report.md without saving
python scripts/build_report.py --dry-run
python scripts/build_report.py

# 12. Optional, on a GPU: local LoRA with system metrics and MFU
python scripts/train_sft_local.py --lora-r 8
python scripts/train_sft_local.py --lora-r 32
python scripts/train_sft_local.py --lora-r 8 --no-grad-ckpt
```

## Run on your own GPU (no W&B Inference credits needed)

Everything still logs to W&B and Weave; only the model serving and training run on your machine.

```bash
# Fine-tuning env (one GPU): the versions the logged runs used
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements-local-gpu.txt
python scripts/train_sft_local.py --show-example                                    # check the rendered format
python scripts/train_sft_local.py --lora-r 8 --no-grad-ckpt --max-steps 3 --eval-steps 3   # smoke test (most memory)
for s in 0 1 2; do python scripts/train_sft_local.py --lora-r 8 --seed $s; python scripts/train_sft_local.py --lora-r 32 --seed $s; done
python scripts/train_sft_local.py --lora-r 8 --no-grad-ckpt --seed 0               # MFU with checkpointing off

# Serving env (its own venv: vLLM pins its own torch; needs NVIDIA driver >= 580)
uv venv -p 3.12 ~/vllm/.venv && VIRTUAL_ENV=~/vllm/.venv uv pip install -r requirements-serve.txt --torch-backend=auto
wandb artifact get <entity>/ja-text2sql/adapter-<best run name>:best --root adapters/best   # the student adapter
ADAPTER_DIR=adapters/best VLLM=~/vllm/.venv/bin/vllm scripts/serve_vllm.sh         # gpt-oss-120b :8001, Qwen3-4B + LoRA :8002
PY=.venv/bin/python scripts/pipeline_selfhosted.sh   # smoke-gated: evaluations, distillation data, traffic, reports, Report
```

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
| `src/ja_sql/calendar_guard.py` | 年度 guardrail: expected period from the question, date bounds from the SQL, verdict ok / mismatch / unverifiable; `CalendarGuardrail` Weave scorer. No false alarms on the 390 gold queries |
| `src/ja_sql/business.py`, `business_assumptions.json` | Policy curve (safe automation vs wrong answers) with the guardrail applied, threshold choice, monthly value in yen, guardrail effect (prevented / false alarms / missed), cascade replay |
| `src/ja_sql/scorers.py` | Execution accuracy with failure types, answer grounding, efficiency, LLM judge |
| `src/ja_sql/stats.py` | Wilson intervals, McNemar exact test, paired bootstrap |
| `src/ja_sql/serving.py`, `gpu_prices.json` | Serving cost from measured throughput: capacity at a latency SLO, self-hosted vs serverless $ per 1M tokens, break-even volume |
| `src/ja_sql/models.py` | Model presets (W&B Inference, closed model, trained checkpoint) |
| `scripts/` | Data, logging, evaluation, distillation data (`build_distill.py`), traffic simulation, failure mining, Serverless SFT (`train_sft_serverless.py`), business table (`business_report.py`), cascade (`cascade_report.py`), W&B Report (`build_report.py`), local TRL training, paired comparison, serving benchmark (`bench_serving.py`), SQL failure analysis (`tool_errors.py`), alerts (`setup_alerts.py`), saved views (`setup_workspaces.py`), MCP loop (`mcp_loop.py`), student data fix (`make_sft_v2.py`, `pipeline_s2.sh`), unattended-GPU watcher (`watch_vm.sh`), Nebius GPU telemetry (DCGM) and VM logs to W&B (`export_gpu_telemetry.py`) |

## Safety notes

- **SQL comes from model output**, so it runs against a read-only connection. An authorizer denies anything except reads, and a timeout stops runaway queries.
- **All data is synthetic**, with no personal data.
- **No server is started by this repo.** The optional remote scorer (PLAN.md §6) needs a security review before it's exposed.
