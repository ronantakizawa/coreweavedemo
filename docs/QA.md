# Q&A prep

Short answers with the evidence behind them. Numbers are from the runs of 2026-12-08/09 (W&B project
`ronantakizawa-demo/ja-text2sql`); "the report" is the W&B Report.

## The result

**Why gpt-oss-120b + glossary?** It answers the most questions safely of any single model: 89.7% (88.9-90.6% over 3
runs) automatically and correctly, 0 wrong in all 3 runs, 10.3% to an analyst, at $0.00075 a question on W&B Inference
prices. It runs today on W&B Inference with no custom model to host. The next best single model, the fixed 4B student,
answers 82.6%.

**What would you add next?** The fine-tuned student in front of it (a cascade): the student answers what it is sure of,
gpt-oss-120b takes the rest, the guardrail checks both. Replayed on the same 3 runs: 98.0% automated (96.6-99.1%), 0
wrong, 2.0% to an analyst, ¥2.94M a month saved against ¥2.69M. The catch is hosting: it pays when the student is
served per token (a W&B Inference LoRA from W&B Serverless SFT); on a dedicated H200 ($3,942 a month) only from about
2,500 questions a month.

**How sure are you about "0 wrong"?** Not very, and the report says so. 0 wrong out of ~105 auto-answered questions
per run only bounds the wrong-answer rate below about 3% (95% Wilson). Showing it is below the customer's 1% needs
about 380 questions with no errors. The thresholds are also chosen on the same questions. More evaluation questions is
the first next step.

**Isn't the saving made up?** The assumptions are (1,000 questions a month, 30 minutes each, ¥6,000/hour, ¥50,000 per
wrong number reaching a manager); the rates are measured. The Business case page in the console recomputes everything
when you move them, and the sensitivity run (`business_report.py --volume 500 --max-wrong 0.02`) is logged.

**Isn't synthetic data a weakness?** It was, so v3 retrained the student on real public data and tested it on
databases it never saw. The training data: Spider in MultiSpider's human Japanese, BIRD in our Japanese translation
(published as BIRD-SQL-Japanese) and the 166 calendar examples. The tests: two manufacturing databases held out of
BIRD (560 questions), Spider dev and BIRD dev. The 4B went from 26% to 49% on the manufacturing databases (lenient
scoring), tying gpt-oss-120b (50%, p = 0.58). The factory test is still synthetic: Japanese fiscal-calendar
questions with exact answers don't exist publicly. Its effects (glossary +22 points, the guardrail, the data fix
+50) are trustworthy as directions; 94% or "0 wrong" are not a forecast for real users. Week one with a customer:
50-100 questions written by their staff, scored by execution. They tune the gate on that database, and the analysts'
corrections become training data.

**Why 3 samples and agreement as confidence?** It needs no model internals, works on any API model, and turns into a
threshold the customer can set. It triples the cost per question ($0.00075 is still under ¥0.12). The guardrail covers
its blind spot: three samples that share a misreading agree.

**Did the guardrail have bugs?** Yes; a review found two, both fixed on 2026-12-09.
- **A false negative.** It read 'YYYY-MM' bounds as covering whole months. `生産日 BETWEEN '2025-04' AND '2026-03'`
  drops all of March, because '2026-03-15' sorts after '2026-03'. It now reads each bound's operator and knows a month
  or year bound on full dates excludes that period.
- **False alarms on public databases.** It read any 「YYYY年」 as the whole year. It now checks only one closed period
  named in the question's own words, and defers to BIRD's hints.

The factory results didn't change: the same 225 catches and 0 false alarms, and no logged answer used the
March-dropping pattern. On the Spider/BIRD sets, false alarms fell from 94 to 0. `scripts/reguard.py` re-scored every
logged answer, with regression tests in `tests/test_guard_cascade.py`.

**What does the guardrail catch, and what does it miss?** Date ranges that don't match the period in the question
(年度, 上期/下期, 四半期, 令和, 暦年). Across the runs that meet the wrong-answer limit it blocked 186 answers all 3
samples agreed on: all 186 wrong, 0 false alarms (0 also on the 390 gold queries). It is what makes the fixed student
deployable: on confidence alone it can't meet the 1% limit; with the guardrail it answers 82.6% with 0 wrong. It
misses wrong filters or joins (4 such confident wrong answers, all within the 1% limit).

## The comparison

**Is it fair to compare the fine-tuned student with gpt-oss-120b?** As a business comparison, yes: the same 117
questions, agent, scorers, guardrail, threshold rule and cost accounting; it answers "what should the customer
deploy?". As a test of fine-tuning, no: a 4B dense model against a 117B mixture of experts, 166 training examples from
another database, and different prompts (gpt-oss had the glossary). The fair fine-tuning tests hold the model fixed:
base 16.0% -> first fine-tune 31.3% (p = 0.003) -> data-fixed fine-tune 82.6% (one variable, the data: +50.4 points,
p = 4e-16). At the same prompt the picture is mixed: without the glossary the student beats gpt-oss (82.6% vs 72.6%,
one gpt-oss run); with it gpt-oss leads (94.3% vs 57.8%), because the student was trained without the glossary.

**Does the small model beat gpt-oss-120b?** On accuracy, it ties. The 4B fine-tuned on real data (v3):
- calendar test: 96.6% vs 94.3% over 3 runs (no run significantly different);
- unseen manufacturing databases: 48.9% vs 50.4% (p = 0.58);
- Spider dev: +3.2 points (p = 0.053);
- BIRD dev: −5.3 points (p = 0.0002).

Those are lenient numbers. Under the benchmarks' strict scoring v3 appears 9–17 points ahead, but most of that is
answer format (gpt-oss adds helpful extra columns), so I don't claim it. The real difference: they get different
questions right, which the agreement gate uses.

**What is the agreement gate, and why?** Both models answer every question in parallel. An answer goes out
automatically when their queries return the same rows, or else when gpt-oss alone is unanimous; everything else goes
to an analyst.
- **Why it's needed:** on unfamiliar real databases, one model agreeing with itself is not enough evidence. At ~50%
  accuracy, three samples that agree are still wrong too often, so neither model automates anything at a 1% limit.
- **Factory test:** 94.3% automated with 0 wrong in all 3 runs, against 89.7% for gpt-oss alone. It also catches the
  4B's two repeated confident mistakes (it sums downtime minutes for 不良数), because gpt-oss disagrees.
- **Cost:** about $0.002 more per question.
- **Honest limit:** on the public databases no rule stays under 1% wrong everywhere. The rule chosen on BIRD dev
  (15.1% automated, 0.95% wrong, with v3.1 as the student) goes over the limit on manufacturing (1.8%). A gate is tuned per customer database on
  their own questions; until then the assistant drafts for the analyst.

**Did the targeted fix (v3.1) work?** Partly, and the way it was tested matters.
- **The bug:** v3 failed one phrasing in every run, summing downtime for 不良数.
- **The fix:** taught on the training database only, so the factory test stays held out.
- **Checked on a fresh probe:** 27 new questions in phrasings used nowhere else went from 69.1% to 85.2%, so it
  generalizes. The real-database tests didn't move.
- **But not reliable alone:** within the 1% limit in 2 of 3 runs (100% automated with gpt-oss as the fallback). In
  the third run it repeats the mistake. That is why the agreement gate, not the fix, is what we deploy: it stopped
  the mistake in every run.

**Should you fine-tune a bigger model?** Not as the next step. The blocker on real databases is knowing when an
answer is wrong, not accuracy. A bigger student would probably add a few points (an estimate), but would likely still
automate nothing at a 1% limit with self-consistency as the gate. If we want a scaling point, the right "bigger" is
Qwen3-30B-A3B. It has 3B active parameters, so it serves at about the 4B's cost; a dense 14B or 27B costs more per
token than gpt-oss on W&B Inference.

**Is it worth fine-tuning gpt-oss-120b?** Not for this customer now. It already answers 94.3% correctly and automates
89.7% with 0 wrong; a fine-tune could at most win back the 10.3% it escalates, worth about ¥0.3M a month here. A custom
120B model needs its own GPUs unless W&B Inference can serve its adapter, and one H200 costs $3,942 (about ¥0.6M) a
month. Cheaper levers first: look at what it escalates, improve the glossary and prompt, and the cascade, which already
reaches 98% with a cheap fine-tuned model in front. Fine-tuning paid here by making a cheap model good, not by
polishing a model that is already good. It would be worth it at much higher volume, or for failures prompting can't fix.

**Why did the first student fail?** 227 of its 351 queries read a column through the wrong table alias. The training
SQL always used the same letter for the same table (f = 出荷実績, e = 遅延記録, ...), and the model learned the letters
instead of the schema. It also stopped after one error: none of the 166 training examples (nor the large model's 160
distillation trajectories) shows a failed query being fixed. When its query did run it was right (110 of 110 for the
rank-32 student), so it failed loudly rather than wrongly.

**Did the fix work?** Yes. sft-gold-v2 (versioned Artifact, lineage from sft-gold) keeps the 166 questions, varies the
aliases (every rewrite checked by execution to return the same rows) and adds 35 failed-query recoveries. Same model,
rank, seed and settings as the rank-8 student: 33.0% -> 82.6% accuracy over 3 runs (paired: +50.4 points, 95% CI 41.0
to 60.7; 61 questions only v2 got right, 2 only v1), failed queries 234 -> 13. What it still misses: 10 年度 and 10
四半期 questions per run. Training took 2 minutes; the whole run (training plus 9 evaluations) 17 minutes, about $1.50.

**Why does the glossary hurt the student?** It was trained without the glossary in its prompt. With it, it reads
calendar years as fiscal years: calendar-year questions 100% -> 0%, overall 82.6% -> 57.8%. A student meant to run
with the glossary has to be trained with it; that's the next run.

**Rank 8 or 32?** Same task accuracy (32.5% vs 31.6%, p = 1.0) although rank 32 reached a 7x lower validation loss.
Rank 32 also looped: in 26% of its answers at least one attempt hit the 4,096-token limit (rank 8: under 1%), so it costs
70% more per question. Validation loss on the training schema picked the worse adapter; pick checkpoints on task
accuracy.

**Did you check the judge?** Against execution accuracy on the student's answers: precision 0.88, recall 0.93. Most of
those wrong answers have no result at all, which is easy; expect lower numbers on subtler mistakes.

## Cost and infrastructure

**Why not self-host gpt-oss-120b?** Measured on one H200 with vLLM: it serves 13,752 tokens/s within the latency limit,
which is $0.109 per 1M tokens at $5.40/GPU-hour, against $0.054 on W&B Inference. It never pays on one GPU.

**When does a student pay?** As a cascade tier, the value is the analyst time it saves, not cheaper tokens: +8.3 points
of automation is worth about ¥0.25M a month at 1,000 questions. Served per token it pays at any volume; on a dedicated
H200 ($3,942 a month) from about 2,500 questions a month (a smaller GPU would lower that; the 4B student needs a
fraction of an H200: ≥84,000 tokens/s at 1.9 s p95 per call). Self-hosting also fits when data can't leave the
customer's GPUs.

**Does the cascade pay?** With the first student, no: it answered only 31.6% itself, automation stayed at 89.7%, and
every question paid for a student call first ($0.0035 vs $0.00075). With the fixed student, yes: 98.0% automated, 0
wrong, the large model handles only 15.4% of questions. Without the guardrail the same cascade lets 6.6% through wrong.

**What GPU efficiency did training get?** MFU 8.3% with gradient checkpointing, 11.7% without: 1.4x the throughput at
50 GiB peak memory (17.5 GiB with it). NVIDIA DCGM counters from Nebius monitoring show the tensor cores active about
14% of the time either way, so the gain is the recomputation checkpointing no longer does. Low in absolute terms
because LoRA on a 4B model with short sequences is memory-bound; fine for 2-minute runs. Chart:
`selfhosted/figures/gpu_training_efficiency.png`.

**Where is the GPU telemetry?** The Nebius monitoring agent records NVIDIA DCGM counters on every VM every ~20 s.
`export_gpu_telemetry.py` copies them to W&B: the run `gpu-telemetry-nebius` (charts per VM), the Artifact
`nebius-gpu-telemetry` (CSV), the VM logs as the Artifact `vm-logs`, and per-run averages (`nebius/*`) on each
training run next to its MFU. The watcher runs it after every GPU session.

## The platform

**What did W&B give you that you wouldn't have otherwise?** The evaluation traces turned "31% accuracy" into a cause in
minutes (alias errors, visible on every failing tool call); the fix was a new dataset version, and the paired test on
the rerun proved it (+50 points). Artifacts give lineage from dataset to training run to adapter to evaluation. The
report, the saved views and the automations come from scripts, so they're reproducible.

**How would this run in production?** W&B Inference for gpt-oss-120b; the guardrail as a Weave scorer on every answer;
Agent Lens tags (likely-wrong, escalated) and Insights on live traffic; the automations as regression gates on every
evaluation; corrected escalations versioned back into the training data (mine_failures.py -> sft-gold-plus-mined); the
fine-tuned student in front once it can be served per token.

**What went wrong?** A VM was created in the wrong tenant at first (moved; rule: confirm the tenant before creating
anything). A watcher missed the end of a job and the idle H200 ran 3 hours (~$16): its log check used `tail -8` with
several files, which fails on Linux, and its errors were hidden (now: heartbeat, visible errors, first poll must
succeed, and it refuses to start if its Nebius login expires before the job's time cap). The pipelines' step logger
reported every step as successful (fixed and tested). The v2 run's first launch failed in seconds (no PyTorch on the
serving VM) and the fail-fast check stopped it cleanly. The first MFU measurement included evaluation time (fixed;
those runs are tagged).

## Japanese specifics

**Why is 年度 hard?** 2024年度 is April 2024 to March 2025; models read it as the calendar year. 上期 is April to
September; 第3四半期 is October to December of the fiscal year; 令和6年 is 2024. Without the glossary, gpt-oss gets 43% of
年度 questions and 64% of 四半期 questions right; with it, 100%. The fixed student still gets only 29% of 年度 questions.
