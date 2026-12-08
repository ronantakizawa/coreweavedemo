# Product feedback (CoreWeave Forge / W&B), from building the demo

Each item: what happened, the evidence, and a suggestion. Found 2026-12-08/09 with wandb 0.31.3, weave 0.54.1,
wandb-workspaces (current), and the hosted W&B MCP server.

## Bugs and gaps

1. **Weave links point at wandb.ai on a Forge account.** The wandb SDK finds the Forge host from the API key
   (`api.forge.coreweave.com`); Weave doesn't, so `weave.init` prints `https://wandb.ai/...` and `call.ui_url` returns
   wandb.ai links. Setting `WANDB_BASE_URL=https://api.forge.coreweave.com` is worse: Weave then looks for a trace
   server at `api.forge.coreweave.com/traces`, which answers "Weave is not available on the server". The fix that
   works is `WANDB_APP_URL=https://forge.coreweave.com/wandb`. Suggestion: Weave should resolve hosts the same way the
   wandb SDK does.
2. **The agents summary shows 0 tokens.** `list_weave_agents_tool` (and, we expect, the Agents table) adds up
   invoke_agent spans; the SDK records usage only on chat spans (1.54M input / 227K output tokens over 62 conversations
   here). Suggestion: roll child chat-span usage up to the agent.
3. **Manual agent spans have no messages unless you record them yourself.** Agent Lens' instrumentation check failed
   its one required rule ("Model calls have no messages") on all 1,807 chat spans. Meanwhile the OpenAI autopatch
   records the same calls, with messages, as Weave calls that the Agents view doesn't use. Suggestion: link autopatched
   calls to the current turn, or capture messages in `start_llm` when the OpenAI client is used inside it.
   (`diagnose_agent_lens_instrumentation_tool` found this immediately and verified the fix: excellent tool.)
4. **The MCP evaluation summary doesn't see EvaluationLogger scores.** `summarize_evaluation_tool` returns
   `"scores": {}` for imperative (EvaluationLogger) evaluations that have 5 scorers each, per-task rows show only a
   status, and `eval_name` doesn't match the evaluation's display name.
5. **MCP results link to wandb.ai for Forge runs** (`query_wandb_tool` returns `url: https://wandb.ai/...`).
6. **`Api.automations()` lists nothing on Forge** while GraphQL `project.triggers` returns the 8 automations created
   through the same SDK. Re-running a setup script therefore creates duplicates unless it queries GraphQL itself.
7. **`Report.from_url` reads width "readable"** for a report whose saved spec says "fluid" (cosmetic).
8. **New Forge account, no inference credits.** Serverless Inference answered 402 `insufficient_quota`, which blocked
   the W&B Inference path and Serverless SFT; the demo ran on a rented H200 instead. A small trial credit would let a
   new user reach the first evaluation.

## Worked well

- Weave EvaluationLogger with nested agent traces: one click from a failing row to the exact tool call and SQL error.
- W&B MCP for analysis: counts, trace queries and run diagnosis reproduced the failure analysis exactly (351 queries,
  227 alias errors); `diagnose_run_tool` correctly called the training healthy, which made the point that only the
  evaluation on the customer's schema reveals the failure.
- Automations with ARIA prompts: easy to script; thresholds can be set from measured baselines.
- wandb-workspaces knows Forge's `/wandb` app path; saved views and reports can be built and updated in place from code.
- The hosted MCP's quota error is clear and actionable (25 traces per detailed query on the shared profile).
