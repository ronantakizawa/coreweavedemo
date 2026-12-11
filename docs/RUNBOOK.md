# Demo runbook

A 25-minute walk-through of the Japanese analytics assistant on CoreWeave Forge (W&B Weave + W&B Models), with
the click path, what to say, and a fallback for every live step. Numbers are from the runs of 2026-12-08/09.

## Links (project `ronantakizawa-demo/ja-text2sql`)

| What | Link |
|---|---|
| W&B Report (start and end here) | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/reports/A-Japanese-analytics-assistant-that-answers-safely-and-runs-cheaply--VmlldzoxODQyMjc4Mw== |
| View: Demo 1 - Deploy decision | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql?nw=v699ckl9v6u |
| View: Demo 2 - Training the student | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql?nw=b1xa863acmf |
| View: Demo 3 - Serving benchmark | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql?nw=z01j01ooj3j |
| Weave (traces, evaluations, agents) | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/weave |
| GPU telemetry (Nebius DCGM, both VMs) | https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/runs/nebius-gpu-telemetry |
| Deck charts (PNG + CSV) | `selfhosted/figures/` (training efficiency, training timeline, serving VM's night) |
| Repo (private) | https://github.com/ronantakizawa/coreweavedemo |

Not yet opened in a browser (check the day before): the Weave Evaluations compare page, the Agents view, the
Automations list and the artifact lineage graph. Find them from the project's left sidebar and paste the URLs here.

## The day before

1. **Pick the live backend** for the console and the MCP questions.
   - Forge credits arrived: W&B Inference presets (`gpt-oss-120b`, `qwen3.6-35b-a3b`); nothing to start.
   - No credits: `selfhosted/demo.sh up` on the Mac (12.5 minutes in the 2026-12-09 test; $5.40 an hour while the VM runs). It starts
     the H200 VM, copies the repo, starts gpt-oss-120b and Qwen3-4B with the v2, v3 and v3.1 adapters on it
     (`selfhosted/demo_up.sh`), smoke-tests one question through the agreement gate, starts the watcher (it stops the VM
     when the demo ends, or after 4 hours) and opens the SSH tunnel the console uses. Then run the console it prints:
     `CONSOLE_MODEL=vllm-gpt-oss-120b CONSOLE_STUDENT=vllm-qwen3-4b-sft-v3-1 CONSOLE_LARGE=vllm-gpt-oss-120b streamlit run app/console.py`.
     After the demo: `selfhosted/demo.sh down` (stops the models; the watcher stops the VM). The Nebius CLI login must
     last past the cap: log in first (any `nebius` command).
   - Neither: skip the live console; show a saved trace and `docs/mcp_loop_output.txt`.
2. **Dry run** everything below once, with a timer.
3. `python scripts/mcp_loop.py` (2 min): confirms the MCP server and the numbers; its output is the fallback.
4. `streamlit run app/console.py`: ask one 年度 question; open the Business case page and move the volume slider.
5. In Claude Code (repo folder, W&B MCP from `.mcp.json`): ask question 1 from step 7 below; check it answers.

## 30 minutes before

- Tabs, in order: Report · Demo 1 view · Weave Evaluations (compare gpt-oss-120b vs gpt-oss-120b + glossary) · one
  failing trace (a 四半期 question without the glossary) · console · Demo 2 view · artifact lineage (sft-gold ->
  training run -> adapter; sft-gold -> sft-gold-v2 -> v2 training run -> adapter) · Claude Code · Demo 3 view · Business case page · Automations.
- Close Slack and email; zoom the browser to 125%.

## Click path (27 min)

| Min | Show | Say | If it breaks |
|---|---|---|---|
| 0-2 | Report, Bottom line | Plant managers wait days for numbers; can an assistant answer most of them safely, and what's the cheapest way to run it? Recommendation: gpt-oss-120b + glossary + guardrail: 89.7% answered automatically, 0 wrong in 3 runs, 10.3% to an analyst. Next: a second opinion from the 4B fine-tuned on real data reaches 94.3% with 0 wrong in all 3 runs. | Read it from `results/report.md`. |
| 2-6 | Demo 1 view, then Weave Evaluations compare | Same 117 held-out questions, 3 samples each, repeated runs. The glossary (six lines of calendar rules) is the biggest lever: 72.6% -> 94.9%, p = 2e-7, mostly on 四半期 and 年度 questions (21 of the 26 gained). Open a failing row: the trace shows the model read 2024年度 as the calendar year. | Screenshots in the report (section 2). |
| 6-8 | Report section 3 | Agreement between samples doesn't help when all three share the misreading. The 年度 guardrail checks the SQL's date range against the question: without the glossary, gpt-oss can't meet the 1% limit on confidence alone; with the guardrail it answers 53% with no wrong answers. 0 false alarms on 390 gold queries. | - |
| 8-11 | Console (live) | Model gpt-oss-120b, glossary on. Ask 樹脂部品 / 2023年度 / 不良数 (fiscal year, by product): answered, 3/3 agree, guardrail ok, ground truth correct, trace link to Forge. Untick the glossary and ask again: in the evaluation all 3 samples read 2023年度 as calendar 2023, and the guardrail escalated it. Second example: 東京第一工場 / 2023年度第4四半期 / downtime by cause. Optional: type 2021年度の工場別の生産数の合計を教えてください。 (data the database doesn't hold): it escalates, as both such questions did in the traffic run. Thumbs-up writes feedback onto the trace. | Skip; show the same question's trace from the evaluation (vllm-gpt-oss-120b-n3-t0). |
| 11-15 | Demo 2 view, lineage | A 4B student fine-tuned with LoRA on one H200: rank 8 vs 32 x 3 seeds, MFU, tokens/s, GPU metrics, adapters as Artifacts with lineage. Rank 32 had 7x lower validation loss but the same task accuracy: pick checkpoints on task accuracy. Gradient checkpointing off: 1.4x faster with the tensor cores no busier (Nebius DCGM counters, copied to W&B). | `selfhosted/figures/gpu_training_efficiency.png` |
| 15-19 | Claude Code + W&B MCP (live) | "Why does vllm-qwen3-4b-sft fail?" It reads the Weave evaluation trace: 227 of 351 queries fail on a wrong table alias; the training data always used the same letter per table. Its training run looks healthy (diagnose_run_tool), which is the point: only the evaluation on the customer's schema shows it. The fix, sft-gold-v2 (varied aliases, failed-query recoveries; Artifact with lineage), retrained in 2 minutes: 33% -> 83% accuracy (+50 points, p = 4e-16), alias errors 234 -> 13. Show the paired run. | `docs/mcp_loop_output.txt` (same calls, recorded). |
| 19-21 | Report sections 6-7 | Real data and a second opinion. The same 4B retrained on Spider and BIRD in Japanese (15.6k examples, 34 min on one H200, MFU 23.5%) doubles on databases it never saw (manufacturing 26% -> 49%) and ties gpt-oss-120b there (50%, p = 0.58). Strict benchmark scoring would say it beats gpt-oss by 16 points; that's answer format, so we re-scored leniently. At a 1% limit neither model automates anything on real schemas, because three samples that agree are still wrong too often. Requiring the two models to return the same rows: factory 94.3% with 0 wrong (gpt-oss alone 89.7%), and it catches the 4B's repeated confident mistake (downtime minutes summed for 不良数). On public databases about 15%: a gate is tuned per customer database. | `results/report.md`, sections 6-7. |
| 21-24 | Demo 3 view, Business case page | Serving cost measured, not assumed: gpt-oss self-hosted costs $0.109 per 1M tokens at capacity vs $0.054 on W&B Inference, so it never pays on one GPU. Move the volume slider: at 1,000 questions a month serverless costs under $1. The student pays as a first tier (report section 4: 98% vs 89.7% automated): per token at any volume, on a dedicated H200 from ~2,500 questions a month. | Report section 6. |
| 24-26 | Automations, Agent Lens tags | Regression gates: accuracy < 90%, escalations > 16%, any guardrail block, p95 > 40 s, API errors, judge precision < 0.80, training MFU < 6%, failed runs; each sends ARIA a prompt with the baseline. Agent Lens tags likely-wrong (judge precision 0.88, recall 0.93) and escalated. | List them from `scripts/setup_alerts.py`. |
| 26-27 | Report, What we'd do next | Deploy; replace the invented assumptions with theirs; more evaluation questions (117 only bounds the wrong rate below ~3%); retrain on corrected escalations. | - |

Cuts if short on time: drop the console (8-11) and the automations (24-26): 22 minutes. Console extra, with both models served: route "Agreement gate", ask 2025年の不良数の合計はいくつですか？. The student sums downtime minutes, gpt-oss sums defects; they disagree and gpt-oss's unanimous answer goes out (tier `large`, in the trace). Seen live in the 2026-12-09 test: v3.1 wrote `SUM("停止分") FROM "停止記録"`, gpt-oss answered 6,617 (the gold answer), 5 s per question; 2025年度上期の名古屋工場の不良数 came back agreed (515).

## After

- Stop the VM if one ran: `nebius compute instance stop --id computeinstance-e00nde8vnrs7sawsy8`, then
  `nebius compute instance get --id ... --format json` shows `STOPPED`. A shutdown inside the VM does not stop billing.
- Note the questions you were asked in `docs/QA.md`.
