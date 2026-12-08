"""The demo's MCP loop, rehearsed: the questions an engineer asks an agent (Claude Code with the W&B MCP server in
.mcp.json), answered with the same MCP tool calls the agent makes, so the loop can be checked before the demo and
replayed if the live agent is slow.

  1. Which configuration should we deploy?      query_wandb_tool           (evaluation runs, business metrics)
  2. Why does the fine-tuned student fail?       query_weave_traces_tool    (its evaluation trace)
                                                 count_weave_traces_tool    (tool calls, SQL calls, SQL errors)
  3. Did training look healthy?                  query_wandb_tool, diagnose_run_tool (the chosen adapter's run)
  4. What next?                                  a proposal from the numbers above

Live, ask Claude Code (W&B MCP connected), for example:
  "In ronantakizawa-demo/ja-text2sql, compare the evaluation runs by configuration and tell me which one to deploy."
  "Why does vllm-qwen3-4b-sft fail? Look at the execute_tool calls in its Weave evaluation trace."
  "Was its training run healthy? Then propose the next experiment."

Usage: python scripts/mcp_loop.py [--student vllm-qwen3-4b-sft-n3-t0] [--adapter-run local-Qwen3-4B-Instruct-2507-r32-s1]
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

import httpx

from _common import ENTITY, PROJECT, require_entity

MCP_URL = "https://mcp.withwandb.com/mcp"


class MCP:
    """A minimal client for the hosted W&B MCP server (streamable HTTP, JSON-RPC)."""

    def __init__(self, key: str):
        self.c = httpx.Client(timeout=300)
        self.h = {"Authorization": f"Bearer {key}", "Accept": "application/json, text/event-stream",
                  "Content-Type": "application/json"}
        r = self.c.post(MCP_URL, headers=self.h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "mcp_loop", "version": "1"}}})
        if sid := r.headers.get("mcp-session-id"):
            self.h["mcp-session-id"] = sid
        self.c.post(MCP_URL, headers=self.h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.n = 1

    def call(self, tool: str, **args):
        self.n += 1
        print(f"   -> MCP {tool}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in args.items() if k not in ('entity_name', 'project_name'))})")
        r = self.c.post(MCP_URL, headers=self.h, json={"jsonrpc": "2.0", "id": self.n, "method": "tools/call",
                                                       "params": {"name": tool, "arguments": args}})
        body = r.text
        if "event-stream" in r.headers.get("content-type", ""):
            body = next(line[5:] for line in r.text.splitlines() if line.startswith("data:"))
        msg = json.loads(body)
        if "error" in msg:
            raise RuntimeError(f"{tool}: {msg['error']}")
        text = "".join(x.get("text", "") for x in msg["result"].get("content", []))
        out = json.loads(text) if text.strip().startswith(("{", "[")) else text
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError(f"{tool}: {out.get('message') or out['error']}")
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="vllm-qwen3-4b-sft-n3-t0", help="the student's evaluation (Weave name)")
    ap.add_argument("--adapter-run", default="local-Qwen3-4B-Instruct-2507-r32-s1", help="its training run")
    args = ap.parse_args()
    require_entity()
    m = MCP(os.environ["WANDB_API_KEY"])
    scope = {"entity_name": ENTITY, "project_name": PROJECT}

    print("\n1. Which configuration should we deploy?")
    runs = m.call("query_wandb_tool", **scope, resource="runs", filters={"jobType": "eval"}, limit=100,
                  summary_keys=["accuracy", "biz/automation_rate", "biz/escalation_rate", "biz/usd_per_question"],
                  config_keys=["preset", "glossary"])["items"]
    by = defaultdict(list)
    for r in runs:
        by[(r["config"]["preset"], r["config"]["glossary"])].append(r["summary"])
    rows = sorted(by.items(), key=lambda kv: -sum(s["biz/automation_rate"] for s in kv[1]) / len(kv[1]))
    print(f"   {'configuration':34s} runs  accuracy  safe automation  escalated  $/question")
    for (preset, gl), ss in rows:
        mean = {k: sum(s[k] for s in ss) / len(ss) for k in ss[0]}
        print(f"   {preset + (' + glossary' if gl else ''):34s} {len(ss):4d}  {mean['accuracy']:8.1%}  "
              f"{mean['biz/automation_rate']:15.1%}  {mean['biz/escalation_rate']:9.1%}  {mean['biz/usd_per_question']:.5f}")
    (best_preset, best_gl), _ = rows[0]
    print(f"   => deploy {best_preset}{' + glossary' if best_gl else ''}: the most questions answered safely.")

    print(f"\n2. Why does the fine-tuned student fail? ({args.student})")
    ev = m.call("query_weave_traces_tool", **scope, limit=1, detail_level="schema", columns=["id", "trace_id"],
                filters={"op_name_contains": "Evaluation.evaluate", "display_name": args.student})["traces"][0]
    t = ev["trace_id"]
    count = lambda **f: m.call("count_weave_traces_tool", **scope, filters={"trace_id": t, **f})["total_count"]  # noqa: E731
    tools = count(op_name_contains="execute_tool")
    sql = count(op_name_contains="execute_tool", inputs={"name": "run_sql"})
    bad = count(op_name_contains="execute_tool", output={"$contains": "no such column"})
    # the hosted server's shared profile returns at most 25 traces per query: counts above are exact, this is a sample
    errs = m.call("query_weave_traces_tool", **scope, limit=25, detail_level="full", columns=["inputs", "output"],
                  filters={"trace_id": t, "op_name_contains": "execute_tool",
                           "output": {"$contains": "no such column"}})["traces"]
    msgs = Counter(re.search(r'no such column: [^\s"\\]+', json.dumps(e.get("output"), ensure_ascii=False)).group(0)
                   for e in errs if "no such column" in json.dumps(e.get("output"), ensure_ascii=False))
    print(f"   its evaluation trace has {tools} tool calls, {sql} SQL queries, {bad} failed with 'no such column' "
          f"({bad / max(sql, 1):.0%} of its queries)")
    print(f"   most common errors (sample of {len(errs)}):", ", ".join(f"{k} x{v}" for k, v in msgs.most_common(4)))
    example = next((e for e in errs if "生産実績" in json.dumps(e.get("inputs"), ensure_ascii=False)), errs[0] if errs else None)
    if example:
        q = json.loads(example["inputs"]["args_json"]).get("sql", "")
        print(f"   example: {q[:160]}")

    print(f"\n3. Did training look healthy? ({args.adapter_run})")
    tr = m.call("query_wandb_tool", **scope, resource="runs", limit=5, summary_keys=["eval/base_loss", "eval/best_loss"],
                filters={"display_name": args.adapter_run, "tags": {"$nin": ["sandbox-superseded", "smoke"]}})["items"][0]
    d = m.call("diagnose_run_tool", **scope, run_id=tr["id"], loss_key="train/loss", val_loss_key="eval/loss")
    s = tr["summary"]
    print(f"   validation loss {s['eval/base_loss']:.3f} -> {s['eval/best_loss']:.5f}; overfitting detected: "
          f"{d['overfit_signal']['detected']}; recommendations: {d['recommendations'] or 'none'}")
    print("   => training looks healthy on its own (logistics) validation set; the failure only shows on the factory "
          "schema, which is why the evaluation, not the loss curve, decides.")

    print("\n4. Proposed next step")
    if bad / max(sql, 1) > 0.3:
        print("   The student's SQL reads columns through the wrong table aliases. Fix the training data, one variable: "
              "vary the aliases (and sometimes use none) and add examples where a failed query is followed by a fix; "
              "retrain rank 8; evaluate 3 runs with and without the glossary; paired test against "
              "vllm-qwen3-4b-sft-r8. The deploy decision stays: the large model with the glossary and the guardrail.")
    else:
        print("   SQL errors are not the main failure; look at the failure types in the per_question table next.")


if __name__ == "__main__":
    main()
