# Project summary

Status as of **Wednesday, December 9, 2026, 16:30 JST**. Interview: Thursday, December 17 (assumed).

**Update, December 12:** the W&B Report now shows the rerun of every evaluation on W&B Inference: the Qwen3.8-27B
LoRA trained on Serverless SFT (Dec 10), the untrained 27B and gpt-oss-120b, $87.54 at list prices. The report is the
source of truth for the numbers; the snapshot below is Dec 9's. Everything that ran on the rented GPU, and the
provider's details, are in [selfhosted/README.md](selfhosted/README.md).

A demo for a CoreWeave ASA interview: an assistant that answers Japanese data questions for an invented manufacturer
(5 plants). It writes SQL against the plant database, and it hands the question to an analyst when it isn't sure.
The work runs on W&B Weave and W&B Models on CoreWeave Forge (project
[`ronantakizawa-demo/ja-text2sql`](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql)). The GPUs were
rented by the hour ([selfhosted/README.md](selfhosted/README.md)). The code is in the private repo
[ronantakizawa/coreweavedemo](https://github.com/ronantakizawa/coreweavedemo).

**Bottom line so far.**
- **Deploy now:** gpt-oss-120b with the 年度 glossary and the date guardrail. It answers 89.7% of held-out factory
  questions automatically and correctly, with 0 wrong in 3 runs. That saves an estimated ¥2.69M a month for under $1
  a month of AI cost.
- **Add a second opinion:** the 4B model fine-tuned on real public data (v3). An answer goes out when both models'
  queries return the same rows, or else when gpt-oss alone is sure. That reaches **94.3% automated, 0 wrong in all 3
  runs** (about ¥2.85M a month). The 4B's two repeated confident mistakes never go out, because gpt-oss disagrees.
- **The small model holds its own:** v3 matches gpt-oss-120b on the calendar test (96.6% vs 94.3% over 3 runs, not
  significant) and on unseen real manufacturing databases (48.9% vs 50.4%, p = 0.58). It is 5 points behind on BIRD
  dev and 3 ahead on Spider dev.
- **On unfamiliar real databases, no model or gate is safe for full automation at ≤ 1% wrong.** The bottleneck is
  knowing when an answer is wrong, not model size. A new customer database needs its gate tuned on the customer's own
  questions, and the assistant starts as a draft for the analyst there.
- A student fine-tuned only on our generated data (v2) reached 98.0% in a cascade on the factory test, but it doesn't
  transfer: 36.4% on the manufacturing databases, against v3's 48.9%.

## 1. Goal and decisions

- **The question:** Can an assistant answer most plant managers' data questions safely (wrong answers ≤ 1%)? And what
  is the cheapest way to run it?
- **Decisions:**
  - No slide deck from us; you build your own, using the charts in `selfhosted/figures/`.
  - Yes to a W&B Report.
  - The closed-model baseline is skipped.
  - The repo is a private GitHub repository.
  - GPU work runs only in the rented GPU's demo tenant ([selfhosted/README.md](selfhosted/README.md) names it, and the
    tenant that is never used).
- **Constraint (lifted Dec 11):** the Forge account had no W&B Inference credits (402), so these rounds ran on our own
  H200 with vLLM instead of serverless. On Dec 12 every evaluation in the report was re-run on W&B Inference.

## 2. What we built

- **Agent:**
  - It answers with SQL tool calls: list tables, read the schema, run the query.
  - It samples 3 answers and uses their agreement as its confidence.
  - A **glossary** (6 lines of Japanese calendar rules) explains fiscal years (年度) and the other calendar terms.
  - A **年度 guardrail** blocks SQL whose date range doesn't match the period in the question.
  - It escalates to an analyst below a confidence threshold, chosen per run so wrong answers stay ≤ 1%.
  - **Agreement gate** (new): the fine-tuned student and gpt-oss answer in parallel; an answer goes out when their
    queries return the same rows, else when gpt-oss alone is sure (`agent.answer_agreement`, console route).
- **Evaluation:**
  - 117 held-out questions on the factory database, run through a Weave EvaluationLogger with 5 scorers and nested
    agent traces.
  - Paired McNemar tests and repeated runs back every "better" claim.
  - A business model (analyst time saved, cost of wrong answers, AI cost) and a cascade replay.
- **Training:**
  - LoRA fine-tuning of Qwen3-4B on one H200: v1/v2 on our generated data, v3 on 15,629 real public examples
    (Spider in human Japanese, BIRD in our Japanese translation, plus the calendar examples).
  - Each run logs loss, MFU, tokens/s and memory to W&B. Datasets and adapters are versioned as Artifacts with lineage.
- **Serving:** a vLLM benchmark measures capacity, p95 latency and $/1M tokens, self-hosted against serverless.
- **Demo surfaces:**
  - the W&B Report;
  - 3 saved workspace views;
  - 8 W&B Automations with ARIA prompts;
  - an MCP walkthrough (`scripts/mcp_loop.py`);
  - a Streamlit console with a CFO "business case" page;
  - a runbook, Q&A prep and product feedback in `docs/`.

## 3. Timeline

| When (JST) | What happened |
|---|---|
| Dec 8, day | Template reviewed and fixed. W&B Inference returned 402 (no credits). Local Mac training was too slow, so the work moved to a rented GPU. A VM was first created in the wrong tenant, then moved. |
| Dec 8, 19:20–20:10 | 8 LoRA runs on `ja-sql-gpu-dev`: rank 8 and 32 × 3 seeds, plus 2 runs without gradient checkpointing. |
| Dec 8, 23:15–Dec 9, 00:31 | Pipeline on `ja-sql-gpu-cu13`: 16 evaluations, distillation, traffic simulation, cascade, business report, serving benchmark. |
| Dec 9, 00:31–03:31 | **Incident:** the watcher missed the job's end and the idle H200 ran 3 hours (~$16). The watcher was rewritten. |
| Dec 9, 03:30–08:00 | Report fixes (GPU price verified at $5.40/h), failure analysis, Agents view and Forge link fixes, automations, views, MCP loop, the v2 training-data fix, CFO page, docs. |
| Dec 9, 08:38–08:55 | **v2 retrain** (17 min, ~$1.50): student 33% → 83%. |
| Dec 9, 09:00–10:15 | Cascade with v2 reaches 98%. GPU telemetry forwarded to W&B, deck charts made, report and docs updated, a real-data plan, translation model chosen from WMT26. |
| Dec 9, 10:19–10:45 | **Translation job** (section 7): bake-off, then all of BIRD translated. Published as [ronantakizawa/BIRD-SQL-Japanese](https://huggingface.co/datasets/ronantakizawa/BIRD-SQL-Japanese). |
| Dec 9, 12:47–15:44 | **v3 run** on `ja-sql-gpu-cu13` (~3 h, ~$16): databases, the real-data mix, training (third attempt, 34 min at 13k tokens/s), 13 evaluations. Incidents in section 6. |
| Dec 9, 15:45–16:30 | Lenient re-scoring, paired tests, cascades and the **agreement gate** (replay, live agent, console), all logged to W&B. |
| Dec 9, 16:10–17:17 | **v3.1 run** (~1 h, ~$6): the targeted 不良数 fix, then evaluations. |
| Dec 9, 17:20–18:30 | **Reproducibility.** Three-tier README, `Makefile`, `fetch_inputs.py`, CI. A fresh clone passes `make test` and rebuilds an identical report with `make report`. |
| Dec 9, 23:40–23:50 | **v3.1 serving benchmark** (~10 min, ~$1), the 4B alone with its deployment flags (`--max-lora-rank 8`), loads up to 1,024 concurrent requests: 104,904 tokens/s at capacity (256 concurrent, p95 3.3 s), 7.6× gpt-oss-120b. The first benchmark (v1 adapter, up to 128 concurrent) had only a lower bound. |

## 4. Results (117 held-out factory questions, 3 runs each unless noted)

| Configuration | Accuracy | Answered automatically and correctly | Wrong | To an analyst | $/question | Saving a month |
|---|---|---|---|---|---|---|
| **gpt-oss-120b + glossary** (deploy now) | 94.3% | **89.7%** | 0% | 10.3% | $0.00075 | **¥2.69M** |
| gpt-oss-120b, no glossary (1 run) | 72.6% | 53.0% | 0% | 47.0% | $0.00069 | ¥1.59M |
| Qwen3-4B base | 16.0% | 0% | 0% | 100% | $0.0014 | ¥0 |
| Qwen3-4B base + glossary | 32.2% | 0% | 0% | 100% | $0.0017 | ¥0 |
| Student v1 (rank 8) | 33.0% | 33.0% | 0.3% | 66.7% | $0.0018 | ¥0.86M |
| **Student v2** (training-data fix) | **82.6%** | **82.6%** | 0% | 17.4% | $0.0018 | ¥2.48M |
| Student v2 + glossary | 57.8% | 57.8% | 0% | 42.2% | $0.0021 | ¥1.73M |
| **Cascade: v2 first, then gpt-oss + glossary** | – | **98.0%** | 0% | 2.0% | $0.0020 | **¥2.94M** |
| Student v3 (real data) + glossary | **96.6%** | 0% (2 confident wrong answers per run) | – | 100% | $0.0021 | ¥0 |
| **Agreement gate: v3 and gpt-oss + glossary** | – | **94.3%** | 0% | 5.7% | $0.0028 | **¥2.83M** |

**What we learned:**

1. **The glossary is the biggest lever.** gpt-oss-120b went from 72.6% to 94.9% (+22.2 points, p = 2e-7), mostly on
   quarter (四半期) and fiscal-year (年度) questions. A fiscal year runs April to March, and models read it as the
   calendar year.
2. **The guardrail is what makes automation safe.**
   - It raised fiscal-year-confused gpt-oss (no glossary) from 0% to 53% automated.
   - It blocked 186 confident wrong answers with 0 false alarms, and caused 0 false alarms on 390 correct queries.
   - Without it, the cascade lets 6.6% wrong answers through, and its saving turns negative.
3. **Fine-tuning paid off only after fixing the data.**
   - **v1 failed:** 227 of its 351 queries used the wrong table alias. The training SQL always used the same letter
     for the same table, and no example showed a failed query being fixed.
   - **v2 changed only the data** (aliases varied and checked by execution, 35 recovery examples): 33.0% → 82.6%
     (+50.4 points, p = 4e-16), and failed queries fell from 234 to 13.
   - **What v2 still misses:**
     - fiscal Q4 (0 of 10): it uses October–December instead of January–March;
     - fiscal-year questions with a product filter (1 of 11): it filters on `製品名` (product name) instead of
       `製品区分` (category), because the training database calls that column `カテゴリ`.
   - **The glossary hurts the student** (57.8%), because it was trained without the glossary in its prompt.
4. **Rank 8 matches rank 32 on the task** (p = 1.0), though rank 32 reached a 7× lower validation loss.
   Validation loss on another schema picked the worse model.
5. **The cascade works only with the fixed student.** The student and gpt-oss get different questions wrong. With
   v1 the cascade added nothing.
6. **Serving cost:**
   - Self-hosting gpt-oss-120b costs $0.109 per 1M tokens at capacity, against $0.054 on W&B Inference, so it never
     pays on one GPU.
   - The fine-tuned 4B (v3.1) serves 104,904 tokens/s at capacity (256 concurrent, p95 3.3 s), 7.6× gpt-oss-120b,
     so it costs $0.014 per 1M tokens on its own H200 ($0.018 in the first benchmark, v1 adapter, capacity not reached).
   - A dedicated H200 costs $3,942 a month.
7. **GPU efficiency:** turning off gradient checkpointing raised MFU from 8.3% to 11.7% (1.4× throughput). Peak
   memory went from 17.5 to 50.4 GiB, with the tensor cores no busier (~14%, NVIDIA DCGM from the GPU host). Charts are in
   `selfhosted/figures/`.
8. **The LLM judge** behind the "likely wrong" tag: precision 0.88, recall 0.93.

### Databases never seen in training (v3, one run each)

v3 is the same 4B model and settings as v2, retrained on real public data (section 7). It was tested on databases
it never saw:
- two manufacturing databases held out of BIRD: a bicycle maker and a beer factory (560 questions);
- Spider dev (981, human Japanese);
- BIRD dev (1,480, our translation).

Strict execution accuracy, the benchmarks' own measure, counts an answer with extra columns as wrong (the year and its
count, when the question asks for the year). v3 learned the benchmarks' answer format; gpt-oss didn't. So each cell
also shows **lenient** accuracy: the answer's result contains the gold result exactly (`scripts/rescore_lenient.py`).

| Accuracy: strict / lenient | Manufacturing | Spider dev | BIRD dev |
|---|---|---|---|
| Qwen3-4B, not fine-tuned (+ glossary) | 18.2% / 26.3% | 13.6% / 17.4% | 19.0% / 22.7% |
| Student v2 (our generated data) | 31.2% / 36.4% | – | – |
| **Student v3 (real data)** | **47.9% / 48.9%** | **71.2% / 72.0%** | **45.8% / 46.1%** |
| gpt-oss-120b + glossary | 32.0% / 50.4% | 54.6% / 68.8% | 36.6% / 51.4% |

- **Fine-tuning on real data roughly doubles the small model** on databases it never saw. Lenient: +22.7 points on
  manufacturing, +54.5 on Spider and +23.4 on BIRD (all p < 1e-20). The base model often never runs a query (642 of
  981 Spider questions).
- **Against gpt-oss-120b, lenient:** a tie on manufacturing (−1.4 points, 95% CI −6.1 to +3.0, p = 0.58), +3.2 on
  Spider (p = 0.053) and −5.3 on BIRD dev (p = 0.0002). Under strict scoring v3 "wins" by 9–17 points, but most of
  that is answer format. Quote the lenient numbers.
- **The two models get different questions right:** on manufacturing, 76 questions only v3 answers and 84 only
  gpt-oss answers. That is what the agreement gate uses.
- **Calendar test:** v3 96.6% over 3 runs, against v2 82.6% (+11.1 points in run 0, p = 0.019) and gpt-oss 94.3%
  (no run significantly different). But it repeats 2 confident mistakes in every run: for 「2025年の不良数」 it sums
  downtime minutes (停止分) instead of defects. The date guardrail can't see that, so v3 alone fails the 1% limit.

### The safety gate (`scripts/gate_report.py`, replayed from the evaluations, no new model calls)

At the 1% wrong-answer limit, neither model automates anything on the real databases: at ~50% accuracy, three
samples that agree are still wrong too often. A second opinion from a different model is stronger evidence.

| Safe automation · wrong | Factory (3 runs) | Manufacturing | Spider dev | BIRD dev |
|---|---|---|---|---|
| gpt-oss alone (today) | 89.7% · 0% | 0% | 0% | 0% |
| **Same rows, else gpt-oss alone when sure** | **94.3% · 0%** | 22.9% · 4.8% ✗ | 45.9% · 3.7% ✗ | 24.4% · 3.1% ✗ |
| Same rows and both unanimous (chosen on BIRD dev) | 83.2% · 0% | 12.3% · 1.8% ✗ | 34.7% · 2.0% ✗ | 15.1% · 0.95% ✓ |

The student here is v3.1, and the guardrail is the corrected one (see the note below). With v3 as the student, the
BIRD-dev rule lands at 1.01% wrong, just over the limit.

**Guardrail correction (2026-12-09).** A review found two faults in the date check:
- **It passed a range that silently drops March.** `BETWEEN '2025-04' AND '2026-03'` excludes March, because
  '2026-03-15' sorts after '2026-03'.
- **It raised false alarms on public databases.** It read any 「YYYY年」 as a whole calendar year, including months,
  days, ranges, 「以降」 and BIRD's hints.

The fixed guard reads each bound's operator and checks only one period named in the question's own words:
- **Factory test:** unchanged, with 0 false alarms and the same 225 catches. No logged factory answer used the
  March-dropping pattern.
- **Spider/BIRD sets:** false alarms fall from 94 to 0. Its accidental "catches" there go too.

`scripts/reguard.py` re-applied it to every logged answer and corrected the W&B run summaries.

✗ means over the 1% limit. Lenient scoring is used for the real databases.

- **On the factory database** the gate beats gpt-oss alone with 0 wrong in every run.
- **On unfamiliar real databases** the rule that works differs by database. The rule picked on BIRD dev exceeds the
  limit when applied unchanged to manufacturing and Spider. So a gate has to be tuned on the customer's own questions.

### v3.1: a targeted fix for v3's repeated mistake

- **The bug:** v3 failed only the bare 「YYYY年の不良数の合計はいくつですか？」, and in every run. It summed downtime
  minutes; every 不良数 question that named a plant was right.
- **The fix:** taught on the logistics training database, never on the factory test database. 42 bare-total questions
  use every phrasing for every measure, and half of them read the wrong table first; they appear 5 times in the mix.
  It took 1 GPU-hour, about $6.
- **Results:**

| | v3 | v3.1 |
|---|---|---|
| Probe: 27 new factory questions, phrasings used nowhere else (3 runs) | 69.1% | **85.2%** (p = 0.016 in one run) |
| Factory accuracy (3 runs) | 96.6% | 97.2% |
| Alone, within the 1% limit | 0 of 3 runs | **2 of 3 runs** (94.0%, 92.3% automated, 0 wrong) |
| Student-first cascade, within the limit | 0 of 3 runs | **2 of 3 runs, 100% automated with 0 wrong** |
| Real databases, lenient | – | unchanged (all p > 0.4) |

- **Verdict:** the fix generalizes and costs nothing elsewhere, but it isn't reliable alone. In one run it still makes
  the two mistakes, so the agreement gate (94.3%, 0 wrong in every run) stays the deployable safety net.

## 5. Business view

All the money is in analyst time: about ¥3,000 saved per question answered safely, and ¥50,000 lost per wrong number
(invented assumptions). The AI cost is negligible at 1,000 questions a month.

| Hosting | What the fine-tuned student adds |
|---|---|
| Per token (W&B Inference serving our model) | +¥0.25M a month (98.0% vs 89.7% automated) for about $1 more of AI cost |
| Data must stay in-house (one GPU anyway) | +¥0.25M a month: gpt-oss and the 4B model fit on the same H200 |
| A GPU bought only for the student | −¥0.36M a month at 1,000 questions; pays from about 2,500 questions a month |

**Recommendation:**
- Deploy gpt-oss-120b + glossary + guardrail now.
- Add the real-data student as a second opinion (the agreement gate: 94.3%, 0 wrong, about +¥0.14M a month).
  Running both models on every question adds about $0.002 per question.
- On a customer database the models don't know, start in "draft for the analyst" mode, and tune the gate on the
  customer's own questions before automating.

**Caveats:**
- The customer and the factory test are synthetic: the 117 questions come from 26 phrasings over clean, small
  schemas. v3's tests use public databases (Spider, BIRD) in Japanese; BIRD's is machine-translated.
- "0 wrong" on 117 questions only bounds the wrong-answer rate below about 3%. Showing it is under 1% needs about 300
  more questions with no errors.
- The confidence thresholds are chosen on the same questions they are reported on.

## 6. Infrastructure, cost and incidents

- **Compute:** about 14 H200-hours so far on the rented GPU (~$77 at $5.40/h). That includes the 3-hour idle
  incident, the 3-hour v3 run and the 1-hour v3.1 run.
- **Two VMs:**
  - `ja-sql-gpu-dev` (training): stopped. To be deleted by you; its setup logs exist only on its disk.
  - `ja-sql-gpu-cu13` (serving, pipelines, translation): stopped.
- **Safety net:** unattended jobs run under `selfhosted/watch_vm.sh`. It shows a heartbeat, makes errors visible,
  refuses to start if the provider's CLI login (12 hours) expires before its time limit, and stops the VM through the API.
  Afterwards it forwards the GPU telemetry and VM logs to W&B.
- **Incidents and fixes:**
  - a VM created in the wrong tenant (moved);
  - the 3-hour idle VM (watcher rewritten);
  - a log helper that reported every step as successful (fixed and tested);
  - an expired CLI login that could have left a VM running (now checked at start);
  - v2's first launch had no PyTorch on the serving VM (caught in seconds);
  - a cascade replay overwrote a report input (restored; replays now write separate files);
  - a GPU price assumed at $3.50 (verified at $5.40);
  - a 1.5× speed-up figure from a noisy statistic (corrected to 1.4×);
  - Weave links pointing at wandb.ai (now Forge);
  - Agents-view spans without messages (fixed).
  - **v3 run** (all fixed, with lessons recorded):
    - The first training attempt ran out of memory on step 1: length grouping puts the four longest examples
      (~4k tokens) together. The fix was batch 4 with examples up to 3,072 tokens; 94 of 15,723 were left out.
    - Two restarts came from judging speed during warm-up. Throughput rose from 4.9k to 13k tokens/s after step 250.
    - A W&B 503 at start-up stopped one evaluation. It was re-run after the pipeline.
    - The pipeline's `wait` also waited for the model servers, which never exit, so the VM sat idle about 30 min.
      It now waits for its two evaluation chains only.
    - A watcher ssh call hung on a dropped connection, past its time cap. The watcher now uses keepalives.
- **Fixes from a code review (2026-12-09):**
  - **Guardrail:** month bounds and question parsing (above), re-applied to all logged answers.
  - **Threshold choice:** ties now go to fewer wrong answers, then the stricter threshold. No logged number changed:
    21 tied choices moved to a stricter threshold with the same automation and wrong rate.
  - **Agent:** a failed sample (API error, or tool arguments that aren't a JSON object) costs a vote, not the
    question. A run that stops without an answer is escalated. Votes compare results the same way the agreement gate
    does, so column order doesn't matter. These apply to new runs.
  - **Lineage:** evaluations declare the test set they read (`factory-eval`, `factory-probe` or `text2sql-tests-ja`).
    `fix_eval_lineage.py` added the right input to the 19 earlier runs. Their stale `factory-eval` edge can't be
    removed through the API; each of those runs carries a `lineage_note`.
  - **Live demo:** `selfhosted/demo.sh up|down` replaces the runbook's broken commands.
- **Out of credit (Dec 9):** W&B Inference (Forge; the credits arrived Dec 11), OpenAI and the GPU provider's token API.
  Only the rented GPU worked.

## 7. Data: from synthetic to real (done)

- **Why:** synthetic data is fine for controlled comparisons. But one renamed column broke the student on 10 of 11
  questions, so real phrasing and real schemas were the main risk to its value.
- **Training mix `sft-mix-v3`** (`scripts/build_mix.py`, W&B Artifact with lineage from `bird-ja`, `sft-gold-v2` and
  `text2sql-sources`): 15,723 tool-calling conversations, with the glossary in every system prompt:
  - 6,997 Spider questions in MultiSpider's human Japanese (19% dropped because the gold query returns nothing);
  - 7,896 BIRD questions in our translation, excluding the two held-out manufacturing databases (4% dropped because
    the gold SQL is broken);
  - the 166 calendar examples, 5 times over.

  Every gold query is executed. Identifiers are double-quoted and Spider's `"France"`-style values become `'France'`,
  only when the rows stay identical.
- **Test sets `text2sql-tests-ja`** (databases never seen in training): manufacturing (560), Spider dev (981) and BIRD
  dev (1,480).
- **Training:** 1 epoch on one H200, rank 8, batch 4, examples grouped by length, final weights kept. It took 34
  minutes at 13.1k tokens/s, MFU 23.5% (v1: 11.7%), with the tensor cores 22% busy (v1: ~14%).
- **Translation model chosen from the WMT26 human evaluation** (English→Japanese):

  | System | Score | Notes |
  |---|---|---|
  | Lumen | 90.6 | tied first with Gemini 3.1 Pro; open, 14.8B, one GPU |
  | Qingqiu-MT-9B | 85.2 | open |
  | DeepSeek-V4-Pro | 83.2 plain, 90.4 as a draft-review-refine agent | needs 8 GPUs |
  | gpt-oss-120b | 78.2 | open |

- **Bake-off** on Spider dev (1,034 questions) against MultiSpider's human Japanese:

  | Model | COMET | chrF | Database values kept |
  |---|---|---|---|
  | **Qingqiu-MT-9B (chosen)** | 0.898 | 36.6 | **94.7%** |
  | gpt-oss-120b | 0.904 | 39.8 | 87.7% |
  | Lumen | 0.901 | 36.1 | 33.0% |

  Quality was close, so value preservation decided it. Lumen translates database values ('France' → フランス), which
  breaks the gold SQL. The selection rule was changed to put values first before the job reached that step.
- **Result:** all 10,962 public BIRD questions translated (9,428 train, 1,534 dev); 97.1% pass every check, and the
  rest are marked. The translation took about 25 minutes on the H200, ~$2.
- **Published:** [ronantakizawa/BIRD-SQL-Japanese](https://huggingface.co/datasets/ronantakizawa/BIRD-SQL-Japanese)
  (the dataset) and [ronantakizawa/Qwen3-4B-Japanese-Text2SQL](https://huggingface.co/ronantakizawa/Qwen3-4B-Japanese-Text2SQL) (the v3.1 LoRA adapter, with a model card)
  on Hugging Face (CC BY-SA 4.0, Parquet, card in your usual format; `scripts/publish_hf_dataset.py`).
- **W&B lineage:** `text2sql-sources` → `translate-bird-ja` run → `translation-bakeoff` and `bird-ja`.

## 8. In W&B (Forge)

- [W&B Report](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/A-Japanese-analytics-assistant-that-answers-safely-and-runs-cheaply--VmlldzoxODQyMjc4Mw==),
  what the demo is presented from (agenda to the end), every diagram and chart drawn by W&B from logged tables
  (`scripts/report_figures.py`); the full analysis is `results/report.md`.
- Views: [deploy decision](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql?nw=v699ckl9v6u),
  [training](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql?nw=b1xa863acmf),
  [serving](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql?nw=z01j01ooj3j).
- GPU telemetry: NVIDIA DCGM counters for both VMs, every ~20 s, in a W&B run; each training run carries its own
  averages next to its MFU ([selfhosted/README.md](selfhosted/README.md) links them).
- Artifacts: `sft-gold`, `sft-gold-v2`, `sft-mix-v3`, `text2sql-tests-ja`, the adapters, `pipeline-results`,
  `lenient-rescore`, `gate-report`, the GPU telemetry and VM logs, and `text2sql-sources`, plus Weave evaluations
  and traces, the Agents view, and 8 Automations.
- v3 runs: training [`h8kyecl6`](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/runs/h8kyecl6);
  evaluations `eval-*-{manufacturing,spider_dev,bird_dev}_ja-t0`; paired tests `paired-*` and `paired-lenient-*`;
  cascades `cascade-v3-*`; the gate replay `gate-report`.

## 9. Open items

**Waiting on you:**
- delete `ja-sql-gpu-dev` (copy its setup logs first, ~$0.30, or accept losing them);
- connect Slack for the alerts;
- open the unverified pages once before the demo;
- add credits to W&B Inference, OpenAI or Token Factory, if you want serverless.

**Next work:**
1. Done (v3.1): the targeted fix generalizes but isn't reliable alone (2 of 3 runs within the limit). Next would be
   a few more examples, or checkpoint selection on the probe, rather than more of the same data.
2. Add about 300 more fiscal-calendar test questions in new phrasings, plus real human-written questions. With 117
   questions, "0 wrong" only bounds the wrong-answer rate below about 3%.
3. Optional scaling point for the deck: Qwen3-30B-A3B-Instruct-2507 fine-tuned on the same mix (about 3–4 h, ~$20).
   It has 3B active parameters, so it serves at about the 4B's cost. A dense 14B or 27B would cost more per token
   than gpt-oss on W&B Inference, so even a win wouldn't change the recommendation.
4. Replace the invented business assumptions with the customer's numbers.

## 10. Where things are

| What | Where |
|---|---|
| Demo click path, Q&A, product feedback | `docs/RUNBOOK.md`, `docs/QA.md`, `docs/PRODUCT_FEEDBACK.md` |
| Deck charts (PNG + CSV) | `selfhosted/figures/` |
| Offline copy of the report | `results/report.md` |
| Plan and pitfalls | `PLAN.md`, `PITFALLS.md` |
| Main scripts | `scripts/run_eval.py`, `build_deck_report.py`, `report_figures.py`, `build_report.py`, `business_report.py`, `cascade_report.py`, `gate_report.py`, `selfhosted/train_sft_local.py`, `make_sft_v2.py`, `build_mix.py`, `rescore_lenient.py`, `selfhosted/bench_serving.py`, `selfhosted/export_gpu_telemetry.py`, `selfhosted/make_gpu_figures.py`, `selfhosted/translate_questions.py`, `selfhosted/watch_vm.sh` |
| v3 pipeline and analysis | `selfhosted/pipeline_v3.sh` (VM), `selfhosted/pipeline_v3_rerun.sh`, `selfhosted/analyze_v3.sh` (Mac; `V3DB=<test databases>` for lenient scoring and the gate) |
| Task list and lessons (local, not in git) | `tasks/todo.md`, `tasks/lessons.md` |
