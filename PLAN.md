# Plan: a Japanese analytics assistant that saves analyst time without shipping wrong numbers

**Purpose:** the CoreWeave ASA W&B demo, built around a business decision. A Japanese manufacturer wants plant managers to get data answers in seconds instead of days. The demo shows how to answer three questions with W&B:
1. **Can we trust it?** Measured as safe automation rate and wrong-answer rate.
2. **How much does it save?** Analyst hours and yen per month.
3. **What's the cheapest way to run it?** How much traffic needs the large model, once a cheap fine-tuned model answers first (the cascade).

**The loop, using both products and every extra-credit item:**
1. **Weave** traces the assistant. It answers when confident and the **年度 guardrail** passes, and escalates to an analyst otherwise. Signals monitor wrong answers and escalations in production.
2. **W&B Inference** compares open and closed models.
3. Failed and escalated questions become versioned training data (**Artifacts**).
4. **Serverless SFT** trains a cheap student model (3B active parameters) to match a large model. **W&B Models** tracks the runs.
5. The student is re-evaluated in **Weave**. The **cascade** (student → large model → analyst) is replayed from the two evaluations, and a business table decides which configuration to deploy.
6. A coding agent with **W&B MCP / Skills** reads the failures and proposes the next fix.

**The claim, written down before any training:**

> At a wrong-answer rate the customer accepts (≤ 1% of questions), the assistant answers most questions automatically and correctly. With the cheap fine-tuned student answering first, only a minority of questions need the large model, so the cascade matches the large model's automation at a fraction of its cost per answer.

If the student doesn't match the large model, say so. "Here's the trade-off: the large model automates N% more at X× the cost" is still a decision the customer can make.

---

## 1. Customer story and business case (for the slides)

- **Customer:** a Japanese manufacturer with five plants, invented for the demo with synthetic data.
- **Today:** plant managers ask IT or analysts for numbers such as 「2025年度上期の名古屋工場の不良数」 and wait days. The demo assumes about 1,000 questions a month at about 30 analyst-minutes each, roughly ¥3M a month (`business_assumptions.json`).
- **Risk:** a wrong number in a management report costs more than a slow answer. The demo assumes ¥50,000 per wrong answer. The customer's limit is ≤ 1% of questions answered wrongly without review.
- **Why generic models fail:** Japanese companies count the year from April (年度), use 上期/下期 halves and 令和 era years, and often use Japanese table and column names. A generic model reads 「2025年度」 as January–December.
- **What the customer decides:** which model and confidence threshold to deploy, and what it saves per month after AI cost and escalated work.

**Business measures, all as shares of all questions:**

| Measure | Meaning |
|---|---|
| Safe automation rate | Answered automatically **and** correct |
| Wrong-answer rate | Answered automatically but wrong, so it reaches a manager unchecked |
| Escalation rate | Handed to an analyst (「担当者に確認します」) |
| Cost per question | AI cost, including the 3 samples used for confidence |
| Monthly saving | Analyst cost today − (escalated analyst work + wrong-answer cost + AI cost) |

**How confidence works:** each question is answered 3 times, with small random variation between runs. If all 3 return the same result, the assistant answers. If they disagree, it escalates. This is **selective prediction**. A stricter threshold means fewer wrong answers but more escalations. `run_eval.py` traces this trade-off as a curve, and the configuration is chosen at the customer's limit.

---

## 2. Requirement map

| Requirement | Where it's met |
|---|---|
| Weave: tracing / Agent View | `simulate_traffic.py`: conversation → turn → `chat` and `execute_tool` spans. Each turn records `ja_sql.escalated` and `ja_sql.confidence` |
| Weave: evaluations | `run_eval.py`: `EvaluationLogger` with execution accuracy, answer grounding, efficiency and an optional LLM judge, plus business summary metrics. 117 held-out factory questions in 7 categories |
| Weave: Signals | Custom LLM-judge tags `likely-wrong` and `escalated`, plus the Low Quality Response and Response Quality presets (§6). An injected known-bad question checks that they fire |
| Models: experiment tracking | Serverless SFT runs: loss and validation accuracy before and after training. `selfhosted/train_sft_local.py` adds system metrics, **MFU** and tokens/s per GPU |
| Models: comparison | S1 vs S2 vs S3 students against the large-model and prompt-fix baselines, on accuracy **and** business measures. `compare.py` runs paired tests; `business_report.py` builds the decision table |
| Models: Artifacts and lineage | `factory-eval`, `factory-traffic`, `logistics-train`, `sft-gold`, `sft-distill-<teacher>`, `factory-traffic-failures`, `sft-gold-plus-mined`, and the LoRA checkpoints. Lineage: traffic → failures → SFT data → checkpoint → eval results |
| Reproducible repo | `README.md`, pinned `requirements*.txt`, deterministic `make_data.py`, `.env.example`, `business_assumptions.json` |
| Extra: custom eval or monitor | Policy curve (safe automation vs wrong answers), failure types, answer grounding, judge precision and recall |
| Extra: W&B Inference, open vs closed | Large open models (DeepSeek-V4.1-Flash, GLM-5.3, gpt-oss-120b), cheap students (Qwen3.6-35B-A3B, Nemotron 3.5 Lightning) and a closed model |
| Extra: Report | §7, led by the business table |
| Extra: coding-agent loop | §8 |

---

## 3. Lessons from my earlier projects, and what this demo does about them

| Earlier mistake (source) | Rule here | Where |
|---|---|---|
| Treated GPU **utilization** as the goal. Turning gradient checkpointing off was 10.6% faster with 24% less energy per token, but utilization fell from 80% to 77% (Soperator X10) | Optimize **MFU** and tokens per GPU-hour, and keep utilization as a health check only. For the agent, the efficiency measure is **correct answers per dollar**, and latency is end-to-end | `MFUCallback`; `usd_per_correct`; latency p50/p95 |
| Added the strongest cheap baseline last: self-consistency beat fine-tuning on BIRD at 7.8× the cost (Soperator X2) | List every baseline before training (large model, prompt fix, cheap model without training), all with 3-sample voting, and report their cost | `--glossary`; `--vote 3` default |
| Made the claim before sizing the run, and added the out-of-distribution set late (Soperator X1) | Claim and held-out database fixed first. The eval set is on a different database from training. The eval size is stated with its interval (117 questions, roughly ±9 points) | `make_data.py`; Wilson intervals |
| Experiments that couldn't isolate a cause, such as FP8 changing weights and KV cache at once (Soperator X9) | **One variable per run.** The run matrix is in §4 | `train_sft_serverless.py` names; run config |
| Claimed significance before running the paired test (multinode process mistake) | McNemar's exact test plus a paired bootstrap, always on the same questions | `compare.py` |
| Confounded benchmark: 1 GPU vs 2 GPUs on shared nodes, with a queue cap that rejected requests (Olmo and Seed-OSS) | Same tools, `max_steps`, temperature, concurrency and scorer for every system. API errors are counted separately, not as wrong answers | `run_eval.py` `api_errors` |
| Harness mismatch: gsm8k scored 0.0 because of a missing chat template (Argo pipeline) | `--limit 5` smoke test for every model. Track `truncated` and `no_sql` failures. Check that each model actually calls tools | `run_eval.py`; `failure_type` |
| Format drift scored as wrong: strict vs flexible GSM8K (Seed-OSS) | Score result sets by execution, not SQL text. A ratio given as a percentage is its own failure type | `same_result`; `ratio_as_percent` |
| A second epoch overfit, and the last checkpoint was worse (codereview) | Choose the checkpoint on validation: validation accuracy before and after each serverless run, 1 vs 2 epochs compared directly, and `load_best_model_at_end` locally. Promote with an alias | `train_sft_serverless.py`; `selfhosted/train_sft_local.py` |
| A late crash discarded all results (HumanEval, Olmo) | Per-question errors are recorded, not raised. Each trial is written and logged as an Artifact as soon as it finishes | `predict_all`; `eval-results-*` |
| Results deleted at teardown by `force_destroy` (Seed-OSS) | Everything that matters goes into W&B Artifacts and Weave, not cluster storage | Artifacts |
| Health checks never tested, and "passed" without testing anything (Soperator X5) | Inject known-bad turns (unanswerable questions) and confirm the Signals fire | `simulate_traffic.py` `UNANSWERABLE` |
| PEFT kept LoRA adapters in fp32 on a bf16 base: 11.6% of GPU time went to casts (Soperator X6) | Log trainable-parameter dtypes at step 0 | `selfhosted/train_sft_local.py` |
| Unpinned environments (Soperator X7) | Pinned `weave`, `openpipe-art`; git revision in run config | `requirements.txt`; `log_data.py` |
| The 1-GPU reference didn't match the 2-GPU run's batch (Soperator X8) | When scaling the local run, keep the global batch fixed and log `world_size` | `selfhosted/train_sft_local.py` |
| Kernel-only timing, single run, no warm-up (CUDA ZKP) | Latency is end-to-end per question, tool time included, reported as p50/p95 over all questions | `latency_s` |
| An empty result can "match" an empty gold result (this broke SkyRL-SQL's reward on 44% of tasks) | Gold results are non-empty by construction. The scorer requires a real match | `validated()` |
| SFT demonstrations that skip the schema lookup teach the model to guess column names, which only works on the training database | Every demonstration calls `get_schema` for each table the query uses before running it | `gold_trajectory()` |
| A correct query scored wrong because of column order, or because a top-k answer listed only names | Scoring ignores column order and accepts names-only top-k answers | `same_result_lenient()` |
| Trusting an LLM judge without checking it | Run the judge offline on the labelled eval set and report its precision and recall before using it as a Signal | `run_eval.py --judge` |
| Overclaiming (e.g., confusing MFU with goodput; claiming tools I hadn't used) | Define each metric on the slide. This is my first W&B project, built for this demo | slides |
| Model metrics presented as the result, when the customer decides on trust, time and cost | Lead with safe automation, wrong-answer rate, escalation and monthly saving; accuracy is supporting detail | `business.py`; `business_report.py` |

---

## 4. Experiment matrix (one variable per row)

Every row uses the same factory eval set, tools, `max_steps=10`, scorer, and 3 samples per question for confidence. Run 3 trials for the rows that feed the decision.

| # | System | Changes vs previous row | Business question |
|---|---|---|---|
| B1 | Large open model (DeepSeek-V4.1-Flash), base prompt | – | What does an off-the-shelf large model achieve? |
| B2 | B1 + glossary prompt | prompt only | The "buy" option: a large model with a prompt fix |
| B3 | Other large models (GLM-5.3, gpt-oss-120b) and one closed model, with glossary | model only | Open vs closed at the same prompt |
| B4 | Student (Qwen3.6-35B-A3B) + glossary, no training | model only | How far does a cheap model get without training? |
| B4b | Student, no glossary, no training | prompt only | The pre-training reference: S1–S3 are trained and evaluated without the glossary, so S vs B4b changes only the training |
| S1 | Student, SFT on `sft-gold` (logistics demonstrations) | + training | Does training on another company's data transfer? |
| S2 | Student, SFT on `sft-distill-<teacher>` (verified teacher runs) | training data | Distillation: can the student match the teacher? |
| S3 | Student, SFT on `sft-gold-plus-mined` | + mined factory failures | The loop. In-domain, so treat it as an upper bound, not a transfer result |
| L1–L3 | Local Qwen2.5-1.5B LoRA (r=8, r=32, no checkpointing) | rank / checkpointing | System metrics and MFU |

**Decision rule:**
1. Keep the configurations whose wrong-answer rate is ≤ 1% at their chosen threshold.
2. Among those, take the highest **monthly saving**.
3. If two are close, prefer the open model that could run in Japan, then lower p95 latency.

Check the difference with `compare.py` before calling it real, and show the sensitivity with `business_report.py --volume` and `--max-wrong`.

### 4a. The 年度 guardrail

- **Problem:** the confidence check catches *uncertainty* (the 3 samples disagree). It can't catch a *shared misreading*: if a model reads 「2025年度」 as January–December, all 3 samples agree on the same wrong range and the answer goes out confidently wrong.
- **Rule (`calendar_guard.py`):** read the period from the question (年度第N四半期 → 年度上期/下期 → 年度 → 令和N年M月 → YYYY年), read the quoted date literals from the SQL, and compare the covered range.
  - `ok`: the range matches. Exclusive end days (`< '2026-04-01'`) and month-end days such as `'2025-06-31'` are accepted.
  - `mismatch`: clearly different (wrong start, or wrong end) → escalate with 「質問の期間…一致しない可能性があるため、担当者に確認します」.
  - `unverifiable`: the period is named but the SQL has no readable bounds, or only an ambiguous month bound → answered in the default `mismatch` mode, escalated in `strict` mode. The count is logged (`guard/unverifiable`).
- **Checked offline:** 0 false alarms on all 390 gold queries; the calendar-year, `strftime('%Y')` and wrong-quarter misreadings all come out `mismatch`.
- **In Weave:** `guarded_answer()` runs the draft as an op and applies `CalendarGuardrail` with `call.apply_scorer`, so the verdict is stored on every trace (the documented guardrail pattern). Evaluations also log a `calendar_guard` score.
- **Measured per evaluation run:** `guard/prevented` (confident and wrong, blocked), `guard/false_alarms` (confident and right, blocked), `guard/missed` (confident and wrong for another reason), and `biz_noguard/*` (the same samples with the guard off). The guard changes only the decision, not the samples, so both views come from one run.

### 4b. Cascade: how much traffic needs the large model?

- **Policy:** the student answers when it is confident at its own threshold and the guardrail passes. Otherwise the large model tries. If the large model also declines, an analyst answers.
- **Measured without extra API calls:** `cascade_report.py` replays the cascade from the student's and the large model's evaluations on the same questions. Each tier uses the threshold chosen on its standalone run (override with `--threshold`). A question that reaches the large model pays for both tiers.
- **Compared:** student-only, large-only and cascade, each with the guard off and on: safe automation, wrong answers, escalations, $/question, monthly saving and **large-model share**.
- **Live:** `simulate_traffic.py --model trained --fallback deepseek-v4.1-flash` runs the cascade on traffic; each turn carries `ja_sql.tier`.
- **Assumption to say out loud:** the replay assumes the large model behaves on the escalated questions as it did in its full run. That holds up to sampling noise, because the questions and settings are identical.

---

## 5. Run order and budget

1. `python scripts/make_data.py` (offline).
2. `python scripts/log_data.py`: dataset artifacts and the Weave dataset.
3. **Smoke test** every model with `--limit 5`: tool calls work, nothing truncated, no API errors.
4. **Baselines B1–B4b**, 3 trials for B2, B4 and B4b.
5. **Distillation data:** `build_distill.py --teacher <best large model from B2/B3>`. Report the yield, the share of verified-correct runs.
6. **Production simulation:** create the Signals first, then `simulate_traffic.py --model <B2 model> --n 60`.
7. `mine_failures.py`: wrong and escalated turns become `sft-gold-plus-mined`.
8. **Training:** `train_sft_serverless.py` for S1, S2 and S3. Compare validation accuracy.
9. **Evaluate the students:** `TRAINED_MODEL=... run_eval.py --models trained --trials 3`.
10. **Decision table:** `business_report.py results/*_t0.jsonl --log`; paired tests with `compare.py`.
10b. **Cascade:** `cascade_report.py --student <best student>_t0.jsonl --large <B2>_t0.jsonl --log`.
11. **Judge check:** `run_eval.py --judge gpt-oss-120b` for judge precision and recall.
12. **Optional:** local runs L1–L3 on a personal GPU.
13. Build the Report: `build_report.py --dry-run`, then `build_report.py`. Rehearse the MCP loop. Record a fallback video.

**Budget:** each question costs 3 samples × about 3–5 model calls. Prices are in `prices.json` (Forge pricing page, checked 2026-12-08; `PRICES_JSON` overrides). A trained LoRA is priced at its base model's rate. Set a spending cap.

---

## 6. Signals setup

- **Custom LLM-judge tag `escalated`:** definition "The assistant said it will check with a person (担当者に確認します) instead of answering." Track its trend: a rising escalation rate means lost savings. Alert if it rises more than 10 points above the eval-set rate.

- **Presets:** Low Quality Response (tag) and Response Quality (rating, 0–1).
- **Custom LLM-judge tag `likely-wrong`:** use the `JUDGE_DEFINITION` text, include tool calls, and pick a small W&B Inference model as the judge.
  - Thresholds: alert when the 1-hour share of `likely-wrong` turns exceeds the eval-set failure rate of the deployed model plus a margin, or when Response Quality drops below 0.7.
  - Set the threshold from the judge's measured precision and recall (`run_eval.py --judge`), not by guessing.
- **Remote scorer (optional, deterministic):** an HTTPS endpoint that receives each completed turn, extracts the SQL from the answer's ```sql block, reruns it read-only and returns a tag (`sql-error`, `empty-result`, `ok`).
  - **Not built yet.** It needs a public HTTPS endpoint, so before building it, do a security review: bearer-token auth, a read-only synthetic database, the SQLite authorizer (already in `sqlcheck.py`), timeouts, rate limits, no personal data, and taking it down after the interview.
  - Forge also requires an org admin to enable remote scoring and add the host to the allowlist.
- **Failure test:** the two unanswerable questions in `simulate_traffic.py` must come out tagged. If they don't, the monitor isn't working.

---

## 7. Report outline (W&B Report), business first

`build_report.py` builds it with the Report and Workspace API, in the format of the W&B Reports overview: organize runs (one run set per section, filtered by run name), embed live visualizations, describe the findings in text next to the panels, and share as PDF or LaTeX (report menu → Download). It also writes `results/report.md`, the same text with the numbers, as an offline fallback.

0. **Intro and table of contents:** how the report was made, and that panels update as runs are logged.
1. **Bottom line:** the recommended configuration (single model or cascade) in one callout, with its automation, wrong-answer rate and monthly saving.
2. **The business question:** the assumptions table from `business_assumptions.json`.
3. **Benchmark runs** (run set `eval-*`): safe automation / wrong / escalated, monthly saving, cost vs automation, accuracy, the policy-curve table, a run comparer; the decision table as text.
4. **The 年度 guardrail:** wrong-answer rate and automation with the guard off vs on; prevented / false alarms / missed.
5. **Cascade** (run `cascade-report`): automation and wrong answers, cost per question, the cascade table, large-model share.
6. **Training** (runs `ja-sql-*`): training loss and validation accuracy vs step; mined failures and the dataset lineage.
7. **Production monitoring:** traffic summary, Signals / Agent Lens tags, and links to the traces.
8. **What we'd do next**, and **method notes and caveats**.

Sensitivity (half or double the volume, a 2% limit) and the local MFU runs stay in the deck appendix, so the report stays on the decision.

---

## 8. Coding-agent loop (W&B MCP / Skills)

- **Setup:** install `wandb/skills` and connect the hosted W&B MCP server to the coding agent. Claude Code and Codex are documented; other MCP clients work for MCP.
- **Demo prompt:** 「W&B MCP で学生モデル（`trained`）の最新評価から、誤答とエスカレーションの例を取得し、failure_type ごとに分類して、自動化率を最も上げる次の1手（学習データかプロンプトか閾値か）を根拠付きで提案して」.
- **Show:** the agent reads the eval rows, finds that `wrong_date_range` dominates, and proposes adding 年度 examples or the mined data (S3). The next run is the evidence that the suggestion helped.
- Keep one recorded run in case the live agent is slow.

---

## 9. 20-minute run of show (business first)

| Min | Screen |
|---|---|
| 0–3 | **The business case:** managers wait days; ¥3M/month of analyst time; a wrong number costs more than a slow one. Success means safe automation at ≤ 1% wrong, and the cost per answer |
| 3–7 | **Live:** a Japanese question that's answered (trace: tools, SQL, agreement of 3 samples), then one that's escalated with 「担当者に確認します」. Signals tab: the escalated and likely-wrong tags |
| 7–10 | **Why off-the-shelf fails:** B1 vs B2 in Weave Evaluations; drill into a 年度 failure. The policy curve: how the threshold trades automation against wrong answers |
| 10–15 | **Making it cheap:** distillation data (verified teacher runs) as an Artifact, the student training runs, the lineage graph, choosing the checkpoint on validation. Local run with MFU |
| 15–18 | **The decision:** the 年度 guardrail catching a confidently wrong answer (guard off vs on), then the cascade: how much traffic needs the large model, and student-only vs large-only vs cascade on automation, wrong answers, cost and monthly saving; the paired test |
| 18–20 | **The loop:** the coding agent reads the failures through MCP and proposes the next fix. Scaling, what's left to do, product feedback |

---

## 10. Questions to prepare for

- **Where do the business numbers come from?** They're stated assumptions in one file, and the sensitivity is shown on screen. With a real customer, measure ticket volume and analyst time first.
- **Why agreement of 3 samples as confidence?** It's cheap, needs no extra model, and is a standard selective-prediction signal. Weakness: 3 samples can agree on the same wrong answer, which the wrong-answer rate captures. Alternatives: an LLM judge, or more samples at higher cost.
- **Why distillation?** The value is cost and data control. A 3B-active model is far cheaper per answer, and an open model can be hosted in Japan. Rejection sampling (keeping only verified-correct teacher runs) stops the teacher's mistakes reaching the student.
- **Student LoRA rank:** Serverless Training fixes Qwen3.6-35B-A3B at rank 1. If that can't learn enough, Nemotron 3.5 Lightning (3B active, rank 8) is the alternative.
- **Leakage:** eval and traffic are split by query key, training uses a different company's database, and mined failures are asserted disjoint from eval. Limit: shared templates, so this measures in-family transfer. Say so.
- **Why execution accuracy, and why it ignores column order:** many correct SQL strings return the same rows; a names-only top-3 answer is also correct.
- **Why SFT and not RL:** the brief doesn't require RL, SFT is easier to control, and the business table shows whether more is needed. Next step: RL with an execution reward (Arctic-Text2SQL-R1, SkyRL-SQL), starting from the SFT student.
- **Signals:** sampling rate, judge cost, judge precision and recall, alert thresholds, and what happens when the judge is wrong.
- **Scaling:**
  - more traffic: sample Signals and batch evaluations
  - more agents: one project per agent with shared eval datasets
  - more data: more prompts, or the customer's own question logs
  - your own cluster: CKS/SUNK for full system metrics
- **MFU:** the formula, why gradient checkpointing lowers MFU while saving memory, and why MFU rather than utilization.

---

## 11. Product feedback log (fill in while building)

Write down real friction as it happens, with date and detail, for the last 2 minutes of the demo. Examples to check:
- whether Serverless Training (SFT) is available from Japan
- how hard it is to see GPU system metrics with serverless training
- how agent spans relate to `weave.op` calls
- how easy it is to find a remote scorer's errors

## 12. Before building: check

1. Free-plan credits for Serverless Inference and Serverless Training, the GPU-hour rate, and a spending cap.
2. That Serverless Training is available in your region (ToS: "supported geographic locations").
3. That each preset model ID still exists in the catalogue, and supports tool calling.
4. **Personal resources only:** a personal Forge account and compute, synthetic data, and no AWS accounts, time or customer scenarios.
