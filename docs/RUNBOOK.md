# Demo runbook

A 25-minute walk-through of the Japanese analytics assistant on CoreWeave Forge (W&B Weave, W&B Models, Serverless SFT
and W&B Inference), with the click path, what to say, and a fallback for every live step. Numbers are from the W&B
Inference runs of 2026-12-12, the ones the W&B Report shows.

## Links (project `ronantakizawa-demo/ja-text2sql`)

| What | Link |
|---|---|
| W&B Report (start and end here) | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/A-Japanese-analytics-assistant-that-answers-safely-and-runs-cheaply--VmlldzoxODQyMjc4Mw== |
| The training run (Serverless SFT) | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/runs/ja-sql-qwen38-27b |
| The LoRA's lineage (data → run → LoRA → evaluations) | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/artifacts/lora/ja-sql-qwen38-27b/v1/lineage |
| View: the training run's metrics | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql?nw=b1xa863acmf |
| Weave (traces, evaluations, agents) | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/weave |
| The console | `make demo`, then http://localhost:8501 |
| Repo (private) | https://github.com/ronantakizawa/coreweavedemo |

Not yet opened in a browser (check the day before): the Weave Evaluations compare page, the Agents view and the
Automations list. Find them from the project's left sidebar and paste the URLs here.

## The day before

1. **The console:** `make demo` (every model runs on W&B Inference; nothing to start). Ask the default question
   (fiscal year 2025, production by plant): answered automatically, 3/3 agree, guardrail ok, ✅ correct, about 5 s and
   $0.008 with the fine-tuned 27B. Then open the Business case page and move the volume slider.
   - If W&B Inference fails (402: no credits left; 429: too many requests at once), show a saved trace from the
     Report's evaluations instead.
2. **Dry run** everything below once, with a timer.
3. **Fresh monitor traffic** (5 min, ~$0.06): `python scripts/simulate_traffic.py --model gpt-oss-120b --glossary --n 30
   --out traffic_log_monitors.jsonl`. Then check in Weave that the new draft_answer calls carry a `likely-wrong`
   verdict (Traces, filter on the attribute traffic=production) and that the planted unanswerable questions escalated.
4. **Claude Code** in the repo folder (W&B MCP from `.mcp.json`): ask the question from the 18-21 step below and check
   that it answers from the Weave evaluation.

## 30 minutes before

- Tabs, in order: Report · Weave Evaluations (compare `gpt-oss-120b-n3-t0` with `gpt-oss-120b-glossary-n3-t0`) · one
  failing trace (a 年度 question without the glossary) · console · the training run · the LoRA's lineage · Claude Code ·
  Business case page · Automations.
- Close Slack and email; zoom the browser to 125%.

## Click path (25 min)

| Min | Show | Say | If it breaks |
|---|---|---|---|
| 0-2 | Report, project overview | Plant managers wait days for numbers: can an assistant answer most of them safely, and what's the cheapest way to run it? Deploy gpt-oss-120b + glossary + 年度 guardrail: 98.6% answered automatically and correctly, 1 wrong answer in 351, 1.1% to an analyst, $0.00082 a question, about ¥2.82M a month saved. | - |
| 2-6 | Report Part 1 (glossary, confidence, guardrail), then Weave Evaluations compare | The glossary, six lines of calendar rules, is the biggest lever: gpt-oss-120b 82.1% → 99.1%. Without it, gpt-oss reads 「2024年度」 as the calendar year and gets 57% of 年度 questions right. An answer needs its 3 samples to agree; the 年度 guardrail catches the case where they agree on the wrong period. | The Report's figures |
| 6-10 | Console (live) | The default question with the fine-tuned 27B on W&B Inference: answered, 3/3 agree, guardrail ok, ground truth correct, about 5 s and $0.008; open the trace in Weave. Switch to the agreement gate: both models answer and agree. Optional: untick the glossary and ask with gpt-oss-120b; when its samples agree on the calendar year, the guardrail hands the question to an analyst. | The Report's guardrail section and a saved trace |
| 10-14 | The training run, the LoRA's lineage, the Report's training rows | Serverless SFT: register the model, submit the data, get a W&B run and a LoRA Artifact, nothing to provision. 3,984 steps in 1 h 43 min on one GPU, about $4.60. The lineage runs from the data through the run to the LoRA and the evaluation runs that loaded it. In the fiscal-calendar row, 「2025年度」 becomes `BETWEEN '2025-04-01' AND '2026-03-31'`. | The Report's training section |
| 14-18 | Report Part 2 | The fine-tuned 27B ties gpt-oss-120b on the factory test (97.7% vs 98.6%, p = 0.58) and beats it on Spider dev (76.0% vs 69.2%, p < 0.0001); level on BIRD dev and manufacturing. Fine-tuning adds 7 to 19 points over the same 27B untrained. It automates less (88.0% vs 98.6%): its 2-of-3 majorities were wrong 7 times in 39, so it needs all 3 samples to agree. | - |
| 18-21 | Claude Code + W&B MCP (live) | "Which factory questions do the fine-tuned 27B's samples disagree on? Look at its Weave evaluation." The 58 split answers are the next training examples. | The Report's safe-automation section |
| 21-23 | Report Part 3, Business case page | The AI is a rounding error: $0.82 a month for 1,000 questions with gpt-oss-120b, about $8 with the 27B (10×: a dense 27B computes with all its weights for every token, gpt-oss-120b with 5.1B). All the money is analyst time: move the volume slider. Then why the fine-tuned 27B anyway: twice as fast (4.1 s vs 7.9 s), answers in the exact format asked for (strict 60% vs 40% on new databases), ahead on Spider dev, and cheaper wherever the two are priced alike (at OpenRouter's list prices $0.0017 vs $0.0022 a question: W&B Inference prices Qwen3.8-27B 13-18× higher per token); it's the model that improves with the customer's data. | The Report's cost sections |
| 23-24 | Weave Monitors, then Automations | Three layers of signals. The 年度 guardrail scores every call (it blocks). The monitor `monitor-likely-wrong` has an LLM judge on W&B Inference score every production answer: calibrated on 351 labelled answers, it never cried wolf (0 of 329 correct answers flagged) but catches few errors (4 of 22), so every flag is worth a look and 2 a day means something changed; on 32 simulated questions it flagged only the planted unanswerable one. The Automations gate the evaluations (accuracy, escalations, guardrail blocks, latency, API errors, judge precision, MFU, failed runs), each sending ARIA a prompt with the baseline. | The setup_monitors.py docstring |
| 24-25 | Report, What we'd do next | Deploy gpt-oss-120b with the harness on Serverless Inference; more evaluation questions (117 only bound the wrong rate at ~3%); a 3B-active student to bring the cost near gpt-oss-120b's; corrected escalations back into training data. | - |

Cuts if short on time: drop the console (6-10) and the automations (23-24): 20 minutes.

## After

- Stop the console: Ctrl+C in its terminal.
- Note the questions you were asked in `docs/QA.md`.
