"""Claude Haiku 5.5 as the agent, run by Claude Code in headless mode: the closed-model comparison.

The open models run in agent.run_episode, our loop over an OpenAI-compatible API. Here each sample is one headless
Claude Code session (claude -p). It signs in with the Claude Code login of whoever runs it, never an API key: make_client
drops ANTHROPIC_* from the sessions' environment. Every session starts fresh, so the 3 samples of a question are
independent, as they are for the open models. agent.make_client and agent.run_episode hand a preset off to this module
when its base_url is "claude-code" (agent.provider_for).

What stays the same:
  - the system prompt and glossary (--system-prompt replaces Claude Code's own);
  - the three tools, with the same names, descriptions and JSON Schemas (agent.TOOLS). This module serves them to
    the session as an MCP server over stdio (serve()), and they call agent.execute_tool, so the SQL runs exactly as
    it does for the open models;
  - Claude Code's built-in tools are off (--tools ""), so the agent can't read or run anything else: it reaches the
    database only through the three tools;
  - the step limit (--max-turns) and the output budget, 4,096 tokens a model call with thinking included
    (CLAUDE_CODE_MAX_OUTPUT_TOKENS);
  - the result dict, so the vote, the guardrail, the scorers and run_eval.py treat it like any other preset.
What differs:
  - Claude Code's loop makes the model calls, not ours. It adds an identity line and an environment block (working
    directory, platform, date) to the context, and it caches the prompt;
  - there is no temperature: Claude Code sends none, and Claude Haiku 5.5 samples only at its default (1.0). The open
    models' vote samples at 0.7;
  - Claude Code handles empty replies itself, so empty_replies stays 0. A reply that hits the output budget is
    continued by Claude Code, which ends the session with an error after three more tries. That session counts as
    truncated and unfinished, as a cut-off generation does in agent.run_episode.
"""
import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import weave

from .agent import GLOSSARY, SYSTEM, TOOLS, db_path, execute_tool
from .sqlcheck import nontrivial, run_sql

SRC = Path(__file__).resolve().parents[1]  # src/: the MCP server runs this module from it
MAX_OUTPUT_TOKENS = 4096  # a model call's output budget, as agent.run_episode's max_completion_tokens
SERVER = "jasql"  # the MCP server's name in the session; Claude Code names its tools mcp__jasql__<tool>
EPISODE_TIMEOUT_S = 900  # a session that hangs (a stuck MCP server, a stalled API) fails its sample, not the run
# One working directory for every session, outside any repository: Claude Code reads CLAUDE.md files and project
# settings from the working directory, and this one has none
WORKDIR = Path(tempfile.gettempdir()) / "ja-sql-claude-code"
# The plan's usage as the latest session reported it (the share used of the 5-hour and 7-day windows): the sessions
# draw on the Claude Code plan of whoever runs them, so a long run is watched through this file and stopped in time
USAGE_FILE = WORKDIR / "plan_usage.json"


@dataclass
class ClaudeCode:
    """What make_client returns for a Claude Code preset: the command that starts claude, and the sessions'
    environment. A test passes a fake command."""
    command: list[str]
    env: dict = field(repr=False)


def make_client() -> ClaudeCode:
    """The claude CLI on PATH, with the environment its sessions get.

    That environment drops every ANTHROPIC_* variable, because an ANTHROPIC_API_KEY (e.g. from .env) would bill the
    API key instead of the Claude Code login. It also drops every CLAUDE* variable, because a session started from
    inside a Claude Code session would otherwise attach to that session.
    """
    binary = shutil.which("claude")
    if not binary:
        raise RuntimeError("the claude CLI (Claude Code) is not on PATH; install it and sign in with `claude`")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC", "CLAUDE"))}
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(MAX_OUTPUT_TOKENS)
    return ClaudeCode([binary], env)


def command(client: ClaudeCode, model: str, system: str, max_steps: int, effort: str | None,
            server: dict) -> list[str]:
    """The claude -p command line for one sample. The question goes in on stdin."""
    tools = [f"mcp__{SERVER}__{t['function']['name']}" for t in TOOLS]
    cmd = [*client.command, "-p", "--model", model, "--system-prompt", system,
           "--tools", "",  # no built-in tools: no file, shell or web access
           "--strict-mcp-config", "--mcp-config", json.dumps({"mcpServers": {SERVER: server}}),
           "--allowedTools", ",".join(tools),  # the three tools run without a permission prompt
           "--max-turns", str(max_steps),
           # no user or project settings (hooks, plugins), no skills or commands, no saved transcript
           "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
           # every message as a JSON line, so the model calls can be counted; the last line is the result
           "--output-format", "stream-json", "--verbose"]
    return cmd + (["--effort", effort] if effort else [])


def trace_inputs(inputs: dict) -> dict:
    """A sample's inputs as its Weave trace records them: all but the client, whose environment holds the API keys
    of .env (WANDB_API_KEY and the like)."""
    return {k: v for k, v in inputs.items() if k != "client"}


@weave.op(name="claude_code_episode", postprocess_inputs=trace_inputs)
async def run_episode(client: ClaudeCode, model: str, question: str, db: str, *, glossary: bool = False,
                      max_steps: int = 10, temperature: float | None = None, agent_spans: bool = False,
                      provider_name: str = "claude-code", extra_body: dict | None = None) -> tuple[dict, list]:
    """Run one question in a fresh Claude Code session. Returns (result, tool calls), with the same result dict
    as agent.run_episode.

    extra_body holds the session's settings; the claude-haiku-5-5 preset gives {"effort": "medium"}. temperature is
    not sent (see the module docstring), and provider_name is accepted so the signature matches agent.run_episode. A
    Weave op (the client left out of its inputs: trace_inputs), so each sample's tool calls and usage show in the
    trace under draft_answer.

    result["sql"] is the last query that ran without error and returned a non-NULL value, as in agent.run_episode.
    Its rows come from running that query again here, read-only, so they keep SQLite's types (the MCP log holds
    only text).
    """
    if agent_spans:
        # the Agents view spans read OpenAI-format messages; only the console and the traffic simulator ask for them,
        # and both offer W&B Inference models only
        raise NotImplementedError("agent_spans: W&B Inference models only")
    path = db_path(db)
    WORKDIR.mkdir(exist_ok=True)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ja-sql-sample-") as tmp:
        log = Path(tmp) / "tools.jsonl"  # the MCP server appends each tool call here
        server = {"type": "stdio", "command": sys.executable, "args": ["-m", "ja_sql.claude_code_agent"],
                  "env": {"PYTHONPATH": str(SRC), "JA_SQL_DB": path, "JA_SQL_TOOL_LOG": str(log)}}
        cmd = command(client, model, SYSTEM + (GLOSSARY if glossary else ""), max_steps,
                      (extra_body or {}).get("effort"), server)
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=WORKDIR, env=client.env, stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(question.encode()), EPISODE_TIMEOUT_S)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise RuntimeError(f"claude -p: no result after {EPISODE_TIMEOUT_S} s") from None
        events = [json.loads(line) for line in out.decode().splitlines() if line.startswith("{")]
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    res = next((e for e in reversed(events) if e.get("type") == "result"), None)
    if res is None:
        raise RuntimeError(f"claude -p exited {proc.returncode}: {err.decode(errors='replace')[-500:]}")
    # The model's messages, one id per model call. Claude Code reports its own errors as "<synthetic>" messages,
    # with an error code: max_output_tokens when a reply hit the output budget.
    limits = [e["rate_limit_info"] for e in events if e.get("type") == "rate_limit_event"]
    if limits:
        USAGE_FILE.write_text(json.dumps({"time": time.strftime("%H:%M:%S")} | limits[-1].get("unifiedWindows", {})))
    msgs = [e for e in events if e.get("type") == "assistant"]
    model_calls = len({e["message"]["id"] for e in msgs if e["message"].get("model") != "<synthetic>"})
    errors = [e.get("error") for e in msgs if e["message"].get("model") == "<synthetic>"]
    cut_off = "max_output_tokens" in errors
    # A session that hit the step limit or the output budget ends unfinished, as in agent.run_episode. Any other
    # error (the API, the login, the usage limit) fails the sample, which the vote counts.
    if res.get("is_error") and not cut_off and res.get("subtype") != "error_max_turns":
        raise RuntimeError(f"claude -p {res.get('subtype')} {errors}: {str(res.get('result'))[:500]}")
    answer = "" if res.get("is_error") else (res.get("result") or "")
    last_sql, tool_errors, tool_log = None, 0, []
    for i, c in enumerate(calls, 1):
        if c["error"]:
            tool_errors += 1
        elif c["sql"] and c["informative"]:
            last_sql = c["sql"]  # the latest informative result becomes the episode's SQL
        # step: the call's place in the session (the MCP log doesn't see which model call made it)
        tool_log.append({"step": i, "tool": c["tool"], "arguments": c["arguments"][:600], "result": c["text"][:400],
                         "error": c["error"], "recovered": False})
    last_rows = run_sql(path, last_sql)[0] if last_sql else None
    usage = res.get("usage") or {}  # the session's total over its model calls
    result = {
        "answer": answer, "sql": last_sql, "rows": last_rows, "finished": bool(answer),
        "steps": model_calls, "tool_calls": len(calls), "tool_errors": tool_errors, "truncated": int(cut_off),
        "recovered_tool_calls": 0, "empty_replies": 0, "tool_log": tool_log,
        # every input token, cached or not, as for the open models: priced at list price, cache discounts ignored
        "input_tokens": (usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                         + usage.get("cache_read_input_tokens", 0)),
        "output_tokens": usage.get("output_tokens", 0),  # thinking included
        "latency_s": round(time.monotonic() - t0, 3),
    }
    return result, calls


def serve() -> None:
    """The three tools as an MCP server over stdio, for one Claude Code session.

    MCP over stdio is newline-delimited JSON-RPC 2.0. JA_SQL_DB is the database, and JA_SQL_TOOL_LOG is the file each
    call is appended to (run_episode reads it back). A tool error goes back as text that starts with ERROR, as for
    the open models, marked isError.
    """
    path, log = os.environ["JA_SQL_DB"], os.environ["JA_SQL_TOOL_LOG"]
    tools = [{"name": t["function"]["name"], "description": t["function"]["description"],
              "inputSchema": t["function"]["parameters"]} for t in TOOLS]
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:  # a notification (notifications/initialized and the like): no reply
            continue
        reply = {"jsonrpc": "2.0", "id": mid}
        if method == "initialize":  # agree to the client's protocol version; the server offers tools only
            reply["result"] = {"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
                               "serverInfo": {"name": "ja-sql", "version": "1.0"}}
        elif method == "tools/list":
            reply["result"] = {"tools": tools}
        elif method == "tools/call":
            name = msg["params"]["name"]
            arguments = json.dumps(msg["params"].get("arguments") or {}, ensure_ascii=False)
            text, info = execute_tool(path, name, arguments)
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"tool": name, "arguments": arguments, "text": text,
                                    "error": bool(info.get("error")), "sql": info.get("sql"),
                                    "informative": "rows" in info and nontrivial(info["rows"])},
                                   ensure_ascii=False) + "\n")
            reply["result"] = {"content": [{"type": "text", "text": text}], "isError": bool(info.get("error"))}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": f"method not found: {method}"}
        sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    serve()
