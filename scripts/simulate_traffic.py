"""Send simulated production questions through the agent with Agents-view tracing.

Each question is one turn in a conversation (conversation -> turn -> chat / execute_tool spans),
so Signals and Agent Lens tags (LLM judges) can score completed turns, and Agent Lens Insights can cluster
failures. Create the Signals/tags BEFORE running this: judges only score turns that arrive afterwards.
Agent Lens clusters twice a day, so run this at least a day before you need Insights.

Each answer also goes through the 年度 guardrail as a Weave op (draft_answer + CalendarGuardrail scorer).
Those op calls appear in the Weave Traces tab, not in Agent Lens.

Every call is tagged with the Weave attribute traffic=production, the filter the Weave monitors use
(scripts/setup_monitors.py): their LLM judges score this traffic and the console's, never the evaluations.

--fallback runs the cascade live: the cheap model answers first, the large model takes what it declines.

A small share of questions is deliberately unanswerable (a fiscal year with no data). This tests
that the monitors fire on a known failure; an earlier lab left health checks untested and found
they "passed" without testing anything.

The local log keeps the question key so mine_failures.py can attach a reviewed label later
(in this demo the gold SQL plays the role of a human reviewer's correction).

Input: data/factory_traffic.jsonl (make_data.py), the factory questions split apart from the evaluation set.
Output: results/traffic_log.jsonl (or --out), one record per question, written when every question is done.

Usage:
  python scripts/simulate_traffic.py --model deepseek-v4.1-flash --glossary --n 60
  python scripts/simulate_traffic.py --model trained --fallback deepseek-v4.1-flash --glossary --n 60
  python scripts/simulate_traffic.py --model gpt-oss-120b --glossary --n 30 --out traffic_log_monitors.jsonl
"""
import argparse
import asyncio
import random
import uuid

import weave
from weave.conversation import Message

from _common import DATA, RESULTS, WEAVE_PROJECT, read_jsonl, require_entity, write_jsonl
from ja_sql.agent import SYSTEM, answer_cascade, guarded_answer
from ja_sql.models import presets

AGENT = "ja-sql-analyst"  # the agent name the Agents view groups these conversations under
# Periods with no data (the data covers fiscal years 2023-2025): fiscal year 2021, and May of Reiwa 2 (2020)
UNANSWERABLE = ["2021年度の工場別の生産数の合計を教えてください。", "令和2年5月の不良数の合計は？"]


async def main() -> None:
    """Send each question as a one-turn conversation, record what the agent did on the turn, and write the log."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--glossary", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vote", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=1.0)
    ap.add_argument("--guard", default="mismatch", choices=("off", "mismatch", "strict"))
    ap.add_argument("--fallback", help="preset for the second tier (cascade), e.g. deepseek-v4.1-flash")
    ap.add_argument("--out", default="traffic_log.jsonl", help="log file name under results/")
    args = ap.parse_args()

    require_entity()
    weave.init(WEAVE_PROJECT)
    ps = presets()
    cfg = ps[args.model]

    def proj(c):
        """W&B Inference bills usage to team/project; other endpoints get no project."""
        return WEAVE_PROJECT if "wandb.ai" in c["base_url"] else None

    def model_args(c):
        """A preset as draft_answer's model arguments, extra_body included: the Qwen3.8 presets turn thinking off
        there, as in the evaluations (W&B Inference runs Qwen3.8 with thinking on unless told otherwise)."""
        return {"model_name": c["model_name"], "base_url": c["base_url"], "project": proj(c),
                "api_key_env": c.get("api_key_env", "WANDB_API_KEY"), "extra_body": c.get("extra_body")}

    tiers = None
    if args.fallback:  # the cascade: the --model answers first, the --fallback model takes what it declines
        tiers = [("student", model_args(cfg)), ("large", model_args(ps[args.fallback]))]
    rng = random.Random(args.seed)
    pool = read_jsonl(DATA / "factory_traffic.jsonl")
    # a seeded sample of the traffic questions, then the unanswerable ones (no gold SQL)
    rows = rng.sample(pool, min(args.n, len(pool)))
    rows += [{"id": f"unanswerable-{i}", "key": "unanswerable", "question": q, "db": "factory", "gold_sql": None}
             for i, q in enumerate(UNANSWERABLE)]
    log = []
    # One question at a time (its samples still run in parallel). Each question is its own conversation with one
    # turn, so the Agents view shows conversation -> turn -> model and tool spans.
    for r in rows:
        # traffic=production on every call of this question: the Weave monitors' filter (setup_monitors.py)
        with weave.attributes({"traffic": "production"}), \
                weave.start_conversation(agent_name=AGENT, conversation_id=f"traffic-{uuid.uuid4().hex[:8]}"):
            with weave.start_turn(user_message=r["question"], model=cfg["model_name"], agent_name=AGENT,
                                  system_instructions=[SYSTEM]) as turn:
                try:
                    if tiers:
                        result = await answer_cascade(tiers, r["question"], r["db"], n=args.vote,
                                                      threshold=args.threshold, guard=args.guard,
                                                      glossary=args.glossary, agent_spans=True)
                    else:
                        result, _ = await guarded_answer(
                            r["question"], r["db"], threshold=args.threshold, guard=args.guard,
                            **model_args(cfg), n=args.vote, glossary=args.glossary, agent_spans=True)
                    # Visible to Signals / Agent Lens tags and filterable in dashboards.
                    turn.set_attributes({"ja_sql.escalated": result["escalated"],
                                         "ja_sql.confidence": result["confidence"],
                                         "ja_sql.guard_verdict": result.get("guard_verdict", "n/a"),
                                         "ja_sql.escalation_reason": result.get("escalation_reason") or "none",
                                         "ja_sql.tier": result.get("tier", "single")})
                    # the reply the user sees; "(回答なし)" means "(no answer)"
                    turn.record(output_messages=[Message.assistant(result["answer"] or "(回答なし)")])
                except Exception as e:  # noqa: BLE001
                    turn.record_error(e)  # the turn shows as failed, and the run goes on
                    result = {"answer": "", "sql": None, "rows": None, "error": repr(e)[:300]}
        # key, gold SQL and category let mine_failures.py score the answer and attach the reviewed label
        log.append({"id": r["id"], "key": r["key"], "question": r["question"], "db": r["db"],
                    "gold_sql": r.get("gold_sql"), "ordered": r.get("ordered", False),
                    "category": r.get("category", "unanswerable"), **result})
        flag = "ESCALATED" if result.get("escalated") else "auto"
        print(r["id"], flag, "->", (result.get("sql") or "NO SQL")[:80])
    write_jsonl(RESULTS / args.out, log)


if __name__ == "__main__":
    asyncio.run(main())
