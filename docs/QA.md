# Q&A prep

Short answers with the evidence behind them. Numbers are from the runs of 2026-12-08/09 (W&B project
`ronantakizawa-demo/ja-text2sql`); "the report" is the W&B Report.

## The result

**Why gpt-oss-120b + glossary?** It answers the most questions safely: 89.7% (88.9-90.6% over 3 runs) automatically
and correctly, 0 wrong in all 3 runs, 10.3% to an analyst, at $0.00075 a question on W&B Inference prices. The next
best (gpt-oss without the glossary) answers 53.0%.

**How sure are you about "0 wrong"?** Not very, and the report says so. 0 wrong out of ~105 auto-answered questions
per run only bounds the wrong-answer rate below about 3% (95% Wilson). Showing it is below the customer's 1% needs
about 380 questions with no errors. More evaluation questions is the first next step.

**Isn't the saving made up?** The assumptions are (1,000 questions a month, 30 minutes each, ¥6,000/hour, ¥50,000 per
wrong number reaching a manager); the rates are measured. The Business case page in the console recomputes everything
when you move them, and the sensitivity run (`business_report.py --volume 500 --max-wrong 0.02`) is logged.

**Why 3 samples and agreement as confidence?** It needs no model internals, works on any API model, and turns into a
threshold the customer can set. It triples the cost per question ($0.00075 is still under ¥0.12). The guardrail covers
its blind spot: three samples that share a misreading agree.

**What does the guardrail catch, and what does it miss?** Date ranges that don't match the period in the question
(年度, 上期/下期, 四半期, 令和, 暦年). On the deployable runs it blocked 11 confident answers, all wrong, with 0 false
alarms; 0 false alarms on the 390 gold queries. It misses wrong filters or joins (1 such answer got through in one
rank-8 run, inside the 1% limit).

## The comparison

**Is the student comparison fair?** The training comparison changes one variable: the same Qwen3-4B with the same
prompt (no glossary in training or evaluation), only the fine-tune differs: 16.0% -> 31.3% accuracy (+16.2 points,
95% CI 6.8-26.5, McNemar p = 0.003). Against gpt-oss-120b it isn't a fair test of fine-tuning (30x the parameters,
rules in the prompt), but it is the business comparison. Two things are deliberately hard for the student: it trained
on a different database (logistics) than the test (factory), and on only 166 examples.

**So is fine-tuning worse than the baseline?** No. When the fine-tuned student gets a query to run, it is right every
time (110 of 110); the base model is right 24% of the time (56 of 236), mostly on wrong date ranges. It also fails
loudly (a failed query, not a wrong number), so everything it answers can go out: 31% safe automation vs 0% for the
base model with the glossary at the same accuracy.

**Why does it fail?** 227 of its 351 queries read a column through the wrong table alias. The training SQL always used
the same letter for the same table (f = 出荷実績, e = 遅延記録, ...), and the model learned the letters instead of the
schema. It also stops after one error: none of the 166 training examples (nor the large model's 160 distillation
trajectories) shows a failed query being fixed. The fix, sft-gold-v2, is built: varied aliases checked by execution,
and 35 failed-query recoveries. It is one command to train (`scripts/pipeline_s2.sh`).

**Rank 8 or 32?** Same task accuracy (32.5% vs 31.6%, p = 1.0) although rank 32 reached a 7x lower validation loss.
Rank 32 also looped: in 26% of its answers at least one attempt hit the 4,096-token limit (rank 8: under 1%), so it costs
70% more per question. Validation loss on the training schema picked the worse adapter.

**Did you check the judge?** Against execution accuracy on the student's answers: precision 0.88, recall 0.93. Most of
those wrong answers have no result at all, which is easy; expect lower numbers on subtler mistakes.

## Cost and infrastructure

**Why not self-host?** Measured on one H200 with vLLM: gpt-oss-120b serves 13,752 tokens/s within the latency limit,
which is $0.109 per 1M tokens at $5.40/GPU-hour, against $0.054 on W&B Inference. It never pays on one GPU. The 4B
student is cheap to serve ($0.018 per 1M tokens), but even a student as accurate as gpt-oss would need about 5.2M
questions a month to beat sending everything to gpt-oss on W&B Inference. This customer asks 1,000.

**When would the student pay?** At ~5,000x the volume, or when data can't leave the customer's GPUs, or for latency
(4B: 1.9 s p95 per call vs 6.4 s). Then fix the training data first (sft-gold-v2).

**Why does the cascade not pay?** Same automation as the large model alone (89.7%), but every question pays for a
student call first: $0.0035 vs $0.00075 a question. At these prices the large model is even cheaper per question than
the student.

**What GPU efficiency did training get?** MFU 8.1-8.6% with gradient checkpointing, 11.6-11.9% without (1.5x faster at
50 GiB peak memory). Low because LoRA on a 4B model with short sequences is memory-bound; fine for 3-minute runs.

## The platform

**What did W&B give you that you wouldn't have otherwise?** The evaluation traces turned "31% accuracy" into a cause in
minutes (alias errors, visible on every failing tool call). Artifacts give lineage from dataset to training run to
adapter to evaluation. The report, the saved views and the automations come from scripts, so they're reproducible.

**How would this run in production?** W&B Inference for gpt-oss-120b; the guardrail as a Weave scorer on every answer;
Agent Lens tags (likely-wrong, escalated) and Insights on live traffic; the automations as regression gates on every
evaluation; corrected escalations versioned back into the training data (mine_failures.py -> sft-gold-plus-mined).

**What went wrong?** A VM was created in the wrong tenant at first (moved; rule: confirm the tenant before creating
anything). A watcher missed the end of a job and the idle H200 ran 3 hours (~$16): its log check used `tail -8` with
several files, which fails on Linux, and its errors were hidden (now: heartbeat, visible errors, first poll must
succeed). The first MFU measurement included evaluation time (fixed; those runs are tagged).

## Japanese specifics

**Why is 年度 hard?** 2024年度 is April 2024 to March 2025; models read it as the calendar year. 上期 is April to
September; 第3四半期 is October to December of the fiscal year; 令和6年 is 2024. Without the glossary, gpt-oss gets 43% of
年度 questions and 64% of 四半期 questions right; with it, 100%.
