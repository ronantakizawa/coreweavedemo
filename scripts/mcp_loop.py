"""The demo's MCP loop, rehearsed: the questions an engineer asks an agent (Claude Code with the W&B MCP server in
.mcp.json), answered with the same MCP tool calls the agent makes, so the loop can be checked before the demo and
replayed if the live agent is slow.

  1. Which configuration should we deploy?      query_wandb_tool           (factory-test runs, business metrics)
  2. Why does the fine-tuned model automate     query_wandb_tool           (each run's confidence threshold)
     less than gpt-oss-120b?                     count_weave_traces_tool    (its evaluation: split and wrong answers)
                                                 query_weave_traces_tool    (an example)
  3. Did training look healthy?                  diagnose_run_tool          (the Serverless SFT run)
  4. What next?                                  a proposal from the numbers above

Live, ask Claude Code (W&B MCP connected), for example:
  "In <entity>/ja-text2sql, compare the factory-test evaluation runs by configuration and tell me which one to deploy."
  "Why does sft-qwen38-27b automate fewer questions than gpt-oss-120b? Look at its Weave evaluation
   sft-qwen38-27b-glossary-n3-t0."
  "Was its training run ja-sql-qwen38-27b healthy? Then propose the next experiment."

The recorded output of a run is in docs/mcp_loop_output.txt. The client below speaks MCP's streamable HTTP transport
itself: JSON-RPC 2.0 messages POSTed to one URL with the W&B API key as a Bearer token, which is what Claude Code
sends through .mcp.json.

Usage: python scripts/mcp_loop.py [--student sft-qwen38-27b-glossary-n3-t0] [--training-run ja-sql-qwen38-27b]
"""
import argparse
import json
import os
import re
from collections import defaultdict

import httpx

from _common import ENTITY, PROJECT, require_entity
from ja_sql.models import presets
from report_figures import TRAINING_RUN  # the fine-tuned model's training run (CoreWeave Serverless SFT)

MCP_URL = "https://mcp.withwandb.com/mcp"  # the hosted W&B MCP server, the same URL as in .mcp.json


class MCP:
    """A minimal client for the hosted W&B MCP server (streamable HTTP, JSON-RPC)."""

    def __init__(self, key: str):
        """The MCP handshake: an initialize request, then the initialized notification; tool calls come after."""
        self.c = httpx.Client(timeout=300)  # generous: some tools read many traces
        # The server may answer a POST with plain JSON or with an SSE stream, so the client accepts both.
        self.h = {"Authorization": f"Bearer {key}", "Accept": "application/json, text/event-stream",
                  "Content-Type": "application/json"}
        r = self.c.post(MCP_URL, headers=self.h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "mcp_loop", "version": "1"}}})
        if sid := r.headers.get("mcp-session-id"):  # a session the server assigned: every later request carries it
            self.h["mcp-session-id"] = sid
        # a notification has no id and gets no reply: it tells the server the client is ready
        self.c.post(MCP_URL, headers=self.h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.n = 1  # the id of the last request; each call takes the next one

    def call(self, tool: str, **args):
        """Call one MCP tool (tools/call) and return its result: parsed JSON if the text is JSON, else the text."""
        self.n += 1
        # echo the call as the agent would make it, without the entity and project repeated on every line
        print(f"   -> MCP {tool}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in args.items() if k not in ('entity_name', 'project_name'))})")
        r = self.c.post(MCP_URL, headers=self.h, json={"jsonrpc": "2.0", "id": self.n, "method": "tools/call",
                                                       "params": {"name": tool, "arguments": args}})
        body = r.text
        if "event-stream" in r.headers.get("content-type", ""):
            # an SSE reply: the JSON-RPC response is the payload of the first "data:" line
            body = next(line[5:] for line in r.text.splitlines() if line.startswith("data:"))
        msg = json.loads(body)
        if "error" in msg:  # a protocol-level (JSON-RPC) error
            raise RuntimeError(f"{tool}: {msg['error']}")
        text = "".join(x.get("text", "") for x in msg["result"].get("content", []))  # the result's text blocks
        out = json.loads(text) if text.strip().startswith(("{", "[")) else text
        if isinstance(out, dict) and "error" in out:  # a tool-level error comes back as an ordinary result
            raise RuntimeError(f"{tool}: {out.get('message') or out['error']}")
        return out


# a join of a plant ID to an equipment ID, in either order and with or without table names and quotes
SKIPS_EQUIPMENT = re.compile(r'工場ID"?\s*=\s*\S*設備ID|設備ID"?\s*=\s*\S*工場ID')


def newest_per_name(runs: list[dict]) -> list[dict]:
    """The newest run of each name. A re-run keeps its predecessor's name (six gpt-oss-120b runs were re-run after
    the harness learned to re-ask on empty replies), and only the newest is a result."""
    newest = {}
    for r in sorted(runs, key=lambda r: r["created_at"]):  # ISO timestamps sort in time order
        newest[r["display_name"]] = r
    return list(newest.values())


def label(key: tuple[str, bool]) -> str:
    preset, glossary = key
    return preset + (" + glossary" if glossary else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="sft-qwen38-27b-glossary-n3-t0",
                    help="the fine-tuned model's evaluation (Weave name; its W&B run is eval-<name>)")
    ap.add_argument("--training-run", default=TRAINING_RUN, help="its training run (run ID)")
    args = ap.parse_args()
    require_entity()
    m = MCP(os.environ["WANDB_API_KEY"])
    scope = {"entity_name": ENTITY, "project_name": PROJECT}  # every tool call names the W&B project it reads

    print("\n1. Which configuration should we deploy?")
    # the factory-test evaluation runs (job type eval) of this repo's built-in presets (the open models on W&B
    # Inference, and Claude Haiku 5.5 through Claude Code): the summary metrics and config keys the decision needs
    served = sorted(presets(local=False))
    items = m.call("query_wandb_tool", **scope, resource="runs", limit=100,
                   filters={"jobType": "eval", "config.split": "factory_eval", "config.preset": {"$in": served}},
                   summary_keys=["accuracy", "biz/automation_rate", "biz/escalation_rate", "biz/threshold",
                                 "biz/usd_per_question"],
                   config_keys=["preset", "glossary"])["items"]
    by = defaultdict(list)
    for r in sorted(newest_per_name(items), key=lambda r: r["display_name"]):  # t0, t1, t2 in order
        # a configuration is a model preset with the glossary on or off; its repeated runs group together
        by[(r["config"]["preset"], r["config"]["glossary"])].append(r)
    mean = lambda rs, k: sum(r["summary"][k] for r in rs) / len(rs)  # noqa: E731  (a metric's mean over the runs)
    # best first by mean safe automation, which run_eval.py measured within the wrong-answer limit
    rows = sorted(by.items(), key=lambda kv: -mean(kv[1], "biz/automation_rate"))
    print(f"   {'configuration':34s} runs  accuracy  safe automation  escalated  $/question")
    for key, rs in rows:
        print(f"   {label(key):34s} {len(rs):4d}  {mean(rs, 'accuracy'):8.1%}  {mean(rs, 'biz/automation_rate'):15.1%}  "
              f"{mean(rs, 'biz/escalation_rate'):9.1%}  {mean(rs, 'biz/usd_per_question'):.5f}")
    best = rows[0][0]
    print(f"   => deploy {label(best)}: the most questions answered automatically and correctly.")

    run = next(r for rs in by.values() for r in rs if r["display_name"] == f"eval-{args.student}")
    student = (run["config"]["preset"], run["config"]["glossary"])
    print(f"\n2. Why does {label(student)} automate less than {label(best)}? ({args.student})")
    # biz/threshold: the lowest share of the 3 samples that must agree for an automatic answer, chosen per run so
    # that wrong answers stay within 1% (1.00: all 3 agree; 0.67: 2 of 3)
    for key in (best, student):
        print(f"   {label(key):34s} threshold " + " ".join(f"{r['summary']['biz/threshold']:.2f}" for r in by[key])
              + "   safe automation " + " ".join(f"{r['summary']['biz/automation_rate']:.1%}" for r in by[key]))
    # its evaluation in Weave: the newest Evaluation.evaluate of that name (sorted by start, newest first)
    t = m.call("query_weave_traces_tool", **scope, limit=1, detail_level="schema", columns=["id", "trace_id"],
               filters={"op_name_contains": "Evaluation.evaluate", "display_name": args.student})["traces"][0]["trace_id"]
    # one Evaluation.predict_and_score call per question: the agent's answer (output.output) and its scores
    calls = {"trace_id": t, "op_name_contains": "predict_and_score"}
    agreed = {"output.confidence": 1.0}  # all 3 samples gave the same result
    wrong = {"scores.execution_accuracy.correct": False}
    count = lambda **f: m.call("count_weave_traces_tool", **scope, filters={**calls, **f})["total_count"]  # noqa: E731
    n, n_agreed, wrong_agreed = count(), count(output=agreed), count(output=agreed | wrong)
    # The split answers themselves: 2 of the 3 samples agreed, or none did. They are fetched by exact confidence
    # because the hosted server answers $lt on these fields with no matches; at most 25 per query (its cap).
    split = [c for share in (2 / 3, 1 / 3) for c in m.call(
        "query_weave_traces_tool", **scope, limit=25, detail_level="full", columns=["inputs", "output"],
        filters={**calls, "output": {"output.confidence": share}})["traces"]]
    bad = [c for c in split if not c["output"]["scores"]["execution_accuracy"]["correct"]]
    quarter = sum("四半期" in c["inputs"]["example"]["question"] for c in split)  # the fiscal-quarter questions
    print(f"   its evaluation: {n} questions; the samples split on {len(split)}, {quarter} of them fiscal-quarter "
          f"(四半期) questions; wrong: {len(bad)} of the {len(split)} split answers, {wrong_agreed} of the "
          f"{n_agreed} unanimous ones")
    # downtime (停止記録) is recorded per machine: reaching a plant (工場) takes the equipment table (設備) in between
    skip = [c for c in bad if SKIPS_EQUIPMENT.search(c["output"]["output"]["sql"])]
    if bad:
        print(f"   the wrong split answers that join a plant ID to an equipment ID (工場ID = 設備ID), skipping the "
              f"equipment table (設備): {len(skip)} of {len(bad)}")
        print(f"   example: {bad[0]['inputs']['example']['question']}")
        print(f"            {bad[0]['output']['output']['sql']}")
    through = len(bad) + wrong_agreed  # wrong answers if every answer were automatic
    if through / n > 0.01:
        print(f"   => automating the split answers too would let {through} wrong answers through ({through / n:.1%}), "
              f"above the 1% limit, so this run automates unanimous answers only and its {len(split)} split "
              "answers go to an analyst.")

    print(f"\n3. Did training look healthy? ({args.training_run})")
    # diagnose_run_tool reads the run's loss curve: trend, NaN values, overfitting (with a validation loss)
    d = m.call("diagnose_run_tool", **scope, run_id=args.training_run, loss_key="sft/loss/train")
    ls = d["loss_stats"]
    print(f"   training loss {ls['first_value']:.3f} -> {ls['last_value']:.4f} ({ls['trend']}); NaN values: "
          f"{d['nan_warnings'] or 'none'}; recommendations: {d['recommendations'] or 'none'}")
    print("   => the loss is healthy, but it has no validation set: the factory test and the unseen databases decide.")

    print("\n4. Proposed next step")
    if bad and len(skip) > len(bad) / 2:  # one mistake makes most of the wrong answers
        # taught on the training database, whose 遅延記録 -> 配送車 -> 倉庫 mirrors 停止記録 -> 設備 -> 工場: the factory
        # schema stays test-only (make_measure_examples.py fixed an earlier mistake the same way)
        print("   Its wrong split answers sum downtime per plant by joining 停止記録 straight to 工場, skipping 設備. "
              "One variable: add training examples on the logistics database that sum delays per warehouse through "
              "配送車 (遅延記録 -> 配送車 -> 倉庫, the same shape), retrain on Serverless SFT, evaluate 3 runs, and "
              "run a paired test against "
              f"{label(best)}. The deploy decision stays: {label(best)} with the 年度 guardrail.")
    else:
        print("   The wrong answers have no single cause: read them by category in the per_question table next.")


if __name__ == "__main__":
    main()
