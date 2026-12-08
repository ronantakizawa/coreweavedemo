# Research notes and creative options (8 Dec 2026)

This file records what the CoreWeave docs and YouTube channels show, what it changes in our demo, and which creative additions are worth the time. Sources are public CoreWeave/W&B docs and videos. Content was rephrased for compliance with licensing restrictions.

## 1. What's new or different from what PLAN.md assumes

| Finding | Source | What it means for us |
|---|---|---|
| **Agent Lens** is now the recommended UI for agent tracing (public preview). It shares trace data with Weave, so our agent spans appear in both. `weave.op` calls do **not** appear in Agent Lens or the Weave Agents tab, only in Traces. | [What is Agent Lens](https://docs.coreweave.com/products/agent-lens/what-is-agent-lens), [Intro to Traces](https://docs.coreweave.com/products/wandb/weave/cookbooks/Intro_to_Weave_Hello_Trace) | `simulate_traffic.py` (conversation/turn spans) shows in Agent Lens. `run_eval.py` (`weave.op` + `EvaluationLogger`) stays in Weave. Say this split out loud in the demo. Weave still owns evaluations, Ops/Calls and guardrails. |
| Agent Lens **Insights** clusters every turn into fixed failure categories (Incorrect result, Missed requirement, Task misunderstanding, Tool misuse, and others) and user intents. Clustering runs **twice a day** and only for projects with enough data. | [Insights](https://docs.coreweave.com/products/agent-lens/insights) | Free failure analysis. Our main failure (reading 「2025年度」 as Jan–Dec) should land in "Missed requirement" or "Incorrect result". **Pitfall:** run traffic at least a day before the demo, or Insights will say "No completed clustering run". |
| Agent Lens **tags** with "Apply with AI" have an **Alignment** tab: label known turns, run the judge, get a pass rate. The judge only scores *new* turns after you turn it on. | [Create a custom tag](https://docs.coreweave.com/products/agent-lens/tags/create-tag) | This is the judge precision check we planned, built into the product. Create the tags **before** sending traffic. Weave Signals still exist too ([Signals](https://docs.coreweave.com/products/wandb/weave/guides/tracking/view-agent-signals)), so pick one and explain why. |
| **Model Distillation** is a CoreWeave product that runs our loop end to end: proxy captures traffic → dataset → relabel with a stronger model → Serverless SFT → head-to-head / exact-match evals → gradual routing → cost analytics. **Private preview, allowlisted orgs only.** | [Overview](https://docs.coreweave.com/model-distillation/overview), [Supported models](https://docs.coreweave.com/model-distillation/supported-models), [video](https://www.youtube.com/watch?v=3A5UzMQY1OU) | A personal account probably can't use it. Frame our repo as "the same loop built from public pieces, so you can see each step". It also confirms CoreWeave cares about this story. Ask the panel how customers use it. |
| Model Distillation analytics estimates savings by applying the candidate's price to **recorded token counts**, and reports **pricing coverage** (share of calls that had a price). | [Analytics](https://docs.coreweave.com/model-distillation/studio/analytics) | Use the same method and wording in `business_report.py`. We already warn when `PRICES_JSON` lacks a model. Weave's own cost column needs `weave_client.add_cost(...)` for the trained LoRA, or its cost shows blank ([Custom Model Cost](https://docs.coreweave.com/products/wandb/weave/cookbooks/custom_model_cost)). |
| Serverless SFT facts confirmed: LoRA rank is fixed per base model (Qwen3.6-35B-A3B **1**, Gemma 4 26B **1**, Nemotron 3.5 Lightning **8**, Llama 3.1 8B **8**, Qwen3.8-27B **8**). Unsupported fields such as `lora_rank` return **HTTP 422**. Every checkpoint is hosted automatically. 5 GB free storage ≈ 30 LoRAs. 2,000 concurrent requests per user. | [SFT](https://docs.coreweave.com/products/post-training/serverless-training/sft), [Available models](https://docs.coreweave.com/products/post-training/serverless-training/available-models), [Limits](https://docs.coreweave.com/products/post-training/serverless-training/usage-limits) | Our script already matches. Keep Nemotron as the rank-8 fallback. Delete losing checkpoints to stay under 5 GB. |
| **ARIA** (W&B's AI research agent) can read traces, Insights, runs and models, and create tags. Running experiments needs W&B Launch plus your own compute. | [ARIA autoresearch](https://docs.coreweave.com/products/aria/autoresearch), [race-engineer video](https://www.youtube.com/watch?v=2QcPx7rZ4ug) | Use ARIA **chat only** (no Launch) as a second "next fix" agent next to the MCP loop. Skip autoresearch. |
| Weave **guardrails** run a scorer on a call with `result, call = fn.call(...)` then `await call.apply_scorer(scorer)`, so the verdict is stored on the trace. | [Guardrails](https://docs.coreweave.com/products/wandb/weave/guides/evaluation/guardrails), [video](https://www.youtube.com/watch?v=KOwajQfIWC4) | Our escalation is a guardrail in all but name. Recording it as a scorer makes it visible and filterable. |
| **Production feedback**: `call.feedback.add_reaction("👍")` / `add_note(...)` attach human judgment to a call. | [Feedback Prod](https://docs.coreweave.com/products/wandb/weave/cookbooks/feedback_prod) | An analyst's corrected SQL on an escalated question becomes feedback, then training data. |
| W&B's **AI governance toolkit** demo: a review gate with **independent gates** (eval, framework, red team), human decision stored as feedback on the trace, Slack automation on failure. | [video](https://www.youtube.com/watch?v=-dGIUA_LLik) | Basis for the 稟議 (ringi) gate idea below. |
| Product message across the channel: "one AI loop" (Forge connects Agent Lens, Registry, training, evals), "monitor → analyze → evaluate → improve", and "the frontier model is more than you need for the job". | [Forge loop](https://www.youtube.com/watch?v=_u8VsoGyn_U), [Weave production agents](https://www.youtube.com/watch?v=lbo7O4bVKnM), [Model Distillation](https://www.youtube.com/watch?v=3A5UzMQY1OU) | Our story already matches. Use their words: "AI loop", "system of record", "prove it's ready before you roll it out". |
| "Grading AI is harder than it looks": public benchmarks often measure things no real user cares about. | [video](https://www.youtube.com/watch?v=aCxakOUS7vw) | Supports our choice of a customer-specific eval (年度, 上期) over BIRD scores. Quote it when asked "why not BIRD?". |

## 2. Creative options, ranked by value per hour

**Decision (8 Dec 2026): build A (年度 guardrail) and B (cascade) only.** C–F are not being built; they stay here as Q&A material.

### A. 年度 guardrail: a deterministic Japanese business-calendar scorer (≈2 h) — recommended
- **What it is:** a scorer that reads the question and the SQL. If the question says 年度, 上期 or 下期 (or a 令和 year), it checks that the SQL date range runs April–March, or the right half-year. If the range is wrong, the assistant escalates even when all 3 samples agree.
- **How it's wired:** applied with `call.apply_scorer`, logged on every trace, and counted in the business table as "wrong answers prevented".
- **Why it's creative:** it targets the one failure a generic model makes in Japan, runs in milliseconds, and costs nothing per call. It also shows that agreement alone misses *confidently wrong* answers, because three samples can agree on the same misreading of 年度.
- **Demo line:** "Self-consistency catches uncertainty. It doesn't catch a shared misconception. A ¥0 rule catches that."

### B. Cascade routing: student → large model → analyst (≈3 h) — recommended
- **What it is:** the cheap student answers first. If its 3 samples disagree, or the 年度 guardrail fires, it asks the large model. If the large model also disagrees, it escalates to an analyst.
- **What to measure:** cost per question and wrong-answer rate for these 4 configurations:
  - student-only
  - large-only
  - cascade
  - cascade + guardrail
- **Why it's creative:** it turns "small model vs big model" into "how much traffic needs the big model". That's the question Model Distillation's routing answers, and it's a cleaner business answer.
- **Grounding:** the Not Diamond routing cookbook ([link](https://docs.coreweave.com/products/wandb/weave/cookbooks/notdiamond_custom_routing)) and Model Distillation routing.

### C. 稟議 (ringi) gate: the deployment decision as a stored record (≈2 h) — recommended, light version
- **What it is:** Japanese companies approve changes through 稟議 (a written proposal circulated for sign-off). The demo produces one release record per candidate model. It has independent gates:
  1. accuracy gate (safe automation ≥ target)
  2. risk gate (wrong-answer rate ≤ 1%)
  3. cost gate (monthly saving > 0 after AI cost)
  4. safety gate (no destructive SQL, refusal on out-of-scope questions)
- **How approval works:** the approver's decision is stored as feedback on that evaluation's trace, and the W&B Report renders the record.
- **Why it's creative:** it speaks the customer's process language and borrows W&B's own governance pattern. It also answers "who signed off and why" in one place.
- **Keep it light:** a script that writes the gate table, plus one feedback call. No Streamlit app.

### D. Escalations become training data (≈1 h, mostly wiring)
- `mine_failures.py` already collects wrong and escalated questions. Add: the analyst's corrected SQL is attached as `call.feedback.add_note(...)`, then exported into dataset Artifact v2.
- **The point to make:** "Every escalation costs 30 analyst-minutes once, then becomes a training example. The escalation rate should fall release by release." Show v1 → v2 lineage in Artifacts.

### E. Agent Lens Insights + one AI tag, with Alignment (≈1 h, plus a day of waiting)
- Send ~60–100 simulated turns a day early. Show the failure clusters, then "Tag conversations like these" on the 年度 cluster. Show the tag's Alignment pass rate on 10 labelled turns.
- **Risk:** clustering needs "enough data" (threshold not documented), and the judge is billed to your account. Treat this as a bonus; keep the Weave Signals screen as the fallback.

### F. ARIA as a second analyst (≈30 min)
- Ask ARIA in chat to compare the student and large-model evaluations and propose the next change. Compare its answer with the MCP coding-agent answer.
- Skip if time is short. It's a "nice to see", not a requirement.

### Not recommended
- **Model Distillation product:** private preview. Mention it; don't build on it.
- **ARIA autoresearch / W&B Launch:** needs a persistent Launch agent and compute. Too much setup for the gain.
- **RL:** still out of scope (see PLAN.md).
- **Governance toolkit Streamlit app or red-team suites (PyRIT, Garak):** too heavy for a 20-minute demo. The safety gate in C covers the point.

## 3. Suggested demo order with A–D added (20 min)

1. **Business problem (2 min):** 1,000 questions a month, 年度 confusion, ≤1% wrong answers.
2. **Live trace (3 min):** an answered question, then an escalated one. Show the 年度 guardrail firing on a confidently wrong answer.
3. **Evaluation (4 min):** the Leaderboard with business columns. The policy curve for student-only, large-only, cascade and cascade + guardrail.
4. **Training (3 min):** Serverless SFT run, dataset lineage v1 → v2 (escalations became data).
5. **Production (3 min):** Agent Lens Insights or Signals: the 年度 cluster and tag trends.
6. **稟議 gate (2 min):** four gates, the decision, and who approved it.
7. **The loop (2 min):** the MCP agent (and optionally ARIA) proposes the next fix.
8. **Q&A prompts (1 min):** Model Distillation as the productized version; RL as the next step.

## 4. New pitfalls to add to PITFALLS.md

1. Agent Lens Insights needs a completed clustering run (twice a day). Send traffic the day before.
2. AI tags and Signals only score turns that arrive **after** you enable them. Create them first.
3. `weave.op` evaluation calls don't show in Agent Lens. Don't go looking for them there live.
4. Trained-LoRA cost is blank in Weave unless you register it with `add_cost`. Otherwise the cost columns quietly undercount.
5. Compare costs only when pricing coverage is similar across models.
6. Delete losing checkpoints. The 5 GB free storage holds about 30 LoRAs.
7. Self-consistency can't catch a shared misreading. Report "confidently wrong" answers separately from "uncertain" ones.
