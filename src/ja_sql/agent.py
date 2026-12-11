"""Tool-calling text-to-SQL agent over a SQLite database.

One function, run_episode(), drives the agent. It is shared by:
  - SqlAgent.predict (Weave evaluations; traced as weave.op calls),
  - scripts/simulate_traffic.py (Agents view / Agent Lens: conversation -> turn -> chat/tool spans),
  - scripts/train_sft_serverless.py (validation of each trained checkpoint).
"""
import asyncio
import contextlib
import json
import os
import sqlite3
import time
from pathlib import Path

import weave
from openai import AsyncOpenAI
from weave.conversation import Message, ToolCallPart

from .calendar_guard import CalendarGuardrail, calendar_check, guard_blocks
from .sqlcheck import nontrivial, results_agree, run_sql

DATA_DIR = Path(os.environ.get("JA_SQL_DATA", Path(__file__).resolve().parents[2] / "data"))

SYSTEM = (
    "あなたは社内データベースに日本語で答えるデータアナリストです。"
    "必ずツールで実際のテーブルとカラムを確認し、run_sql で SQLite の SQL を実行してから答えてください。"
    "テーブル名・カラム名は二重引用符で囲んでください。"
    "最終回答では結果の数値を日本語で簡潔に述べ、最後に実行した SQL を ```sql``` ブロックで示してください。"
)

# The "prompt fix" baseline: business-calendar rules written into the system prompt.
GLOSSARY = (
    "\n\n業務用語のルール:\n"
    "- 「YYYY年度」は YYYY-04-01 から (YYYY+1)-03-31 まで。\n"
    "- 「上期」は4〜9月、「下期」は10月〜翌年3月。\n"
    "- 第1四半期=4〜6月、第2=7〜9月、第3=10〜12月、第4=翌年1〜3月。\n"
    "- 令和N年 = 西暦 (2018+N) 年。\n"
    "- 「YYYY年」とだけ書かれていれば暦年（1〜12月）。\n"
    "- 率は小数（例: 0.0312）で答える。"
)

TOOLS = [
    {"type": "function", "function": {
        "name": "list_tables", "description": "データベースのテーブル名一覧を返す。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_schema", "description": "テーブルの CREATE 文とサンプル3行を返す。",
        "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]}}},
    {"type": "function", "function": {
        "name": "run_sql", "description": "読み取り専用で SQLite の SELECT を実行し、最大20行を返す。",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
]


def db_path(db: str) -> str:
    """A database name under DATA_DIR (factory, logistics), or the path of any SQLite file (Spider, BIRD).

    The v3 test sets hold the absolute paths of the machine that built them (build_mix.py, under .../v3db/). On
    another machine, V3DB points at the local copy of those databases and the path is resolved under it.
    """
    if db.endswith((".sqlite", ".db")) or os.sep in db:
        root = os.environ.get("V3DB")
        if root and "/v3db/" in db and not os.path.exists(db):
            return str(Path(root).expanduser() / db.split("/v3db/", 1)[1])
        return db
    return str(DATA_DIR / f"{db}.db")


def json_default(v):
    """JSON for values sqlite returns that JSON can't hold (BLOBs)."""
    return f"<{len(v)} bytes>" if isinstance(v, (bytes, bytearray, memoryview)) else str(v)


def _short(v):
    """A sample-row value as the model sees it: long text cut at 60 characters, binary as its size. Real-world
    tables (BIRD) hold long descriptions and blobs that would flood the context; the factory tables are unaffected."""
    if isinstance(v, (bytes, bytearray, memoryview)):
        return json_default(v)
    if isinstance(v, str) and len(v) > 60:
        return v[:60] + "…"
    return v


def _list_tables(path: str) -> str:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return json.dumps([r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")],
                          ensure_ascii=False)
    finally:
        con.close()


def _get_schema(path: str, table: str) -> str:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if not row:
            return f"ERROR: テーブル {table} は存在しません。list_tables で確認してください。"
        sample = con.execute(f'SELECT * FROM "{table.replace(chr(34), chr(34) * 2)}" LIMIT 3').fetchall()
        return row[0] + "\n-- sample rows: " + json.dumps([[_short(v) for v in r] for r in sample], ensure_ascii=False)
    finally:
        con.close()


@weave.op(name="execute_tool")
def execute_tool(path: str, name: str, args_json: str) -> tuple[str, dict]:
    """Run one tool call. Returns (text for the model, info for scoring).

    A Weave op, so every tool call (its arguments, result and any SQL error) is a step in the trace,
    next to the model calls Weave records from the OpenAI client.
    """
    try:
        args = json.loads(args_json or "{}")
    except json.JSONDecodeError:
        return "ERROR: arguments must be JSON", {"error": True}
    if not isinstance(args, dict):  # e.g. a list or a bare string: tell the model, don't crash the episode
        return 'ERROR: arguments must be a JSON object, e.g. {"sql": "SELECT ..."}', {"error": True}
    if name == "list_tables":
        return _list_tables(path), {}
    if name == "get_schema":
        return _get_schema(path, str(args.get("table", ""))), {}
    if name == "run_sql":
        sql = str(args.get("sql", ""))
        rows, cols, err = run_sql(path, sql)
        if err:
            return f"ERROR: {err}", {"sql": sql, "error": True}
        return json.dumps({"columns": cols, "rows": rows[:20], "row_count": len(rows)}, ensure_ascii=False,
                          default=json_default), {"sql": sql, "rows": rows, "error": False}
    return f"ERROR: unknown tool {name}", {"error": True}


def _span(enabled: bool, factory, **kw):
    return factory(**kw) if enabled else contextlib.nullcontext()


def provider_for(base_url: str) -> str:
    """gen_ai.provider.name for a model endpoint, so the Agents view attributes each model call correctly."""
    if "inference.wandb.ai" in base_url or "coreweave" in base_url:
        return "wandb"
    if "api.openai.com" in base_url:
        return "openai"
    if ":11434" in base_url:
        return "ollama"
    return "vllm"  # a self-hosted OpenAI-compatible server (selfhosted/serve_vllm.sh)


def span_messages(messages: list[dict]) -> list[Message]:
    """OpenAI chat messages -> GenAI messages for a model-call span: user text, assistant text and tool calls, tool
    results. System messages are left out: they go in the span's system_instructions."""
    out = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            out.append(Message.user(m.get("content") or ""))
        elif role == "assistant":
            calls = [ToolCallPart(id=tc.get("id", ""), name=tc["function"]["name"],
                                  arguments=tc["function"].get("arguments") or "{}") for tc in m.get("tool_calls") or []]
            out.append(Message.assistant(m.get("content") or "", tool_calls=calls or None))
        elif role == "tool":
            out.append(Message.tool_result(m.get("tool_call_id", ""), m.get("content", "")))
    return out


TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


def recover_tool_calls(content: str, step: int) -> list[dict]:
    """Tool calls a model wrote as text instead of structured tool_calls.

    A known harness mismatch: the serving stack's tool parser misses a call whose <tool_call> tag came
    out garbled (seen with qwen2.5:7b on Ollama). Only a JSON object naming one of our tools, with its
    arguments, counts, so a normal final answer is never read as a call. Every recovery is counted
    (recovered_tool_calls) and reported per run, and the rule is the same for every model.
    """
    decoder, calls, i = json.JSONDecoder(), [], 0
    while (i := content.find("{", i)) != -1:
        try:
            obj, end = decoder.raw_decode(content, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and obj.get("name") in TOOL_NAMES and "arguments" in obj:
            args = obj["arguments"]
            calls.append({"id": f"recovered_{step}_{len(calls)}", "type": "function",
                          "function": {"name": obj["name"], "arguments":
                                       args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
            i = end
        else:
            i += 1
    return calls


# A reply with neither a tool call nor text is not an answer, so the step is asked again (up to this many times).
# gpt-oss-120b on Serverless Inference sends such replies when its server fails to parse a tool call the model wrote:
# the call is left in the reasoning ("... to=functions.get_schema<|channel|>commentary ... {"table": ...}"), measured
# Dec 12, 2026 in about 1 step in 10. Without the retry those samples ended unanswered.
EMPTY_REPLY_RETRIES = 2


async def run_episode(client: AsyncOpenAI, model: str, question: str, db: str, *, glossary: bool = False,
                      max_steps: int = 10, temperature: float = 0.0, agent_spans: bool = False,
                      provider_name: str = "wandb", extra_body: dict | None = None) -> tuple[dict, list]:
    """Run one question to completion.

    Returns (result, transcript). transcript holds the system/user/tool message dicts plus the raw
    assistant Choice objects, which is the format ART needs for training.
    """
    path = db_path(db)
    messages = [{"role": "system", "content": SYSTEM + (GLOSSARY if glossary else "")},
                {"role": "user", "content": question}]
    transcript: list = list(messages)
    last_sql, last_rows, answer = None, None, ""
    steps = tool_calls = tool_errors = in_tok = out_tok = truncated = recovered = empty = 0
    tool_log: list[dict] = []  # compact record of each tool call, for the console and the trace output
    t0 = time.monotonic()
    for steps in range(1, max_steps + 1):
        for _ in range(1 + EMPTY_REPLY_RETRIES):
            with _span(agent_spans, weave.start_llm, model=model, provider_name=provider_name,
                       system_instructions=[messages[0]["content"]]) as llm:
                resp = await client.chat.completions.create(model=model, messages=messages, tools=TOOLS,
                                                            temperature=temperature, max_completion_tokens=4096,  # room for reasoning models
                                                            extra_body=extra_body)  # e.g. vLLM chat_template_kwargs
                choice = resp.choices[0]
                msg = choice.message
                if resp.usage:
                    in_tok += resp.usage.prompt_tokens or 0
                    out_tok += resp.usage.completion_tokens or 0
                if agent_spans:
                    # Agent Lens reads the messages of every model call (its instrumentation check requires them):
                    # what the model saw (messages so far, before this reply is appended) and what it answered.
                    extra = msg.model_extra or {}
                    llm.record(input_messages=span_messages(messages[1:]),
                               output_messages=span_messages([msg.model_dump(exclude_none=True)]),
                               usage=weave.Usage(input_tokens=resp.usage.prompt_tokens,
                                                 output_tokens=resp.usage.completion_tokens) if resp.usage else None,
                               reasoning=extra.get("reasoning_content") or extra.get("reasoning") or None,
                               finish_reasons=[choice.finish_reason] if choice.finish_reason else None,
                               response_id=resp.id, response_model=resp.model)
            if msg.tool_calls or (msg.content or "").strip():
                break
            empty += 1  # neither a tool call nor an answer: ask again (see EMPTY_REPLY_RETRIES)
        if choice.finish_reason == "length":
            truncated += 1  # a cut-off generation is a harness problem, not a model answer: count it
        if msg.tool_calls:
            calls = [(tc.id, tc.function.name, tc.function.arguments) for tc in msg.tool_calls]
            messages.append(msg.model_dump(exclude_none=True))
            transcript.append(choice)
        elif fixed := recover_tool_calls(msg.content or "", steps):
            # Replay the call in proper form, so the model's history stays consistent.
            recovered += len(fixed)
            calls = [(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in fixed]
            repaired = {"role": "assistant", "content": "", "tool_calls": fixed}
            messages.append(repaired)
            transcript.append(repaired)
        else:
            messages.append(msg.model_dump(exclude_none=True))
            transcript.append(choice)
            answer = msg.content or ""
            break
        for call_id, name, arguments in calls:
            tool_calls += 1
            with _span(agent_spans, weave.start_tool, name=name, arguments=arguments, tool_call_id=call_id) as tool:
                # in a thread: a slow query on a large database must not stall the other episodes in flight
                text, info = await asyncio.to_thread(execute_tool, path, name, arguments)
                if agent_spans:
                    tool.result = text
            if info.get("error"):
                tool_errors += 1
            elif "sql" in info and nontrivial(info["rows"]):
                last_sql, last_rows = info["sql"], info["rows"]
            tool_log.append({"step": steps, "tool": name, "arguments": arguments[:600], "result": text[:400],
                             "error": bool(info.get("error")), "recovered": call_id.startswith("recovered_")})
            tool_msg = {"role": "tool", "tool_call_id": call_id, "content": text}
            messages.append(tool_msg)
            transcript.append(tool_msg)
    result = {
        "answer": answer, "sql": last_sql, "rows": last_rows, "finished": bool(answer),
        "steps": steps, "tool_calls": tool_calls, "tool_errors": tool_errors, "truncated": truncated,
        "recovered_tool_calls": recovered, "empty_replies": empty, "tool_log": tool_log,
        "input_tokens": in_tok, "output_tokens": out_tok, "latency_s": round(time.monotonic() - t0, 3),
    }
    return result, transcript


def make_client(base_url: str, api_key_env: str = "WANDB_API_KEY", project: str | None = None) -> AsyncOpenAI:
    # Serverless Inference allows each user 20 requests in flight per model and answers the rest with 429 at once
    # (measured Dec 11, 2026). 8 retries (backoff 0.5 s doubling to 8 s) turn a burst into a wait, not a lost sample.
    kw = {"base_url": base_url, "api_key": os.environ[api_key_env], "max_retries": 8}
    if project:
        kw["project"] = project  # W&B Inference: attributes usage to team/project (OpenAI-Project header)
    return AsyncOpenAI(**kw)


async def run_voted(client: AsyncOpenAI, model: str, question: str, db: str, n: int, **kw) -> dict:
    """Self-consistency baseline: n samples, keep the answer whose result set is most common.

    This is the strongest cheap baseline in the earlier text-to-SQL lab (it beat fine-tuning on
    accuracy at 7.8x the cost), so every comparison here reports it, with its cost.
    """
    kw.pop("temperature", None)
    # A failed sample (API error, context overflow) costs a vote, not the question; only if all fail does it raise
    results = await asyncio.gather(*(run_episode(client, model, question, db, temperature=0.7, **kw)
                                     for _ in range(n)), return_exceptions=True)
    outs = [r[0] for r in results if not isinstance(r, BaseException)]
    if not outs:
        raise next(r for r in results if isinstance(r, BaseException))
    # Votes: samples whose results agree (same rows, any column or row order: sqlcheck.results_agree, the same rule
    # as the cross-model gate). Samples without a usable result don't vote.
    groups: list[list[dict]] = []
    for o in outs:
        if not nontrivial(o["rows"]):
            continue
        g = next((g for g in groups if results_agree(g[0]["rows"], o["rows"])), None)
        g.append(o) if g is not None else groups.append([o])
    top = max(groups, key=len) if groups else []
    # the answer shown: a sample of the winning group that finished with an answer, if any
    best = next((o for o in top if o["finished"]), top[0]) if top else outs[0]
    total = {k: sum(o[k] for o in outs) for k in ("steps", "tool_calls", "tool_errors", "truncated",
                                                     "recovered_tool_calls", "empty_replies", "input_tokens",
                                                     "output_tokens")}
    return best | total | {"latency_s": max(o["latency_s"] for o in outs), "samples": n,
                           "failed_samples": n - len(outs), "vote_share": len(top) / n}


ESCALATION = "この質問は自動回答の確信度が低いため、担当者に確認します。"
GUARD_ESCALATION = "質問の期間（年度・上期・四半期など）と集計した期間が一致しない可能性があるため、担当者に確認します。"
DISAGREE_ESCALATION = "2つのモデルの集計結果が一致しないため、担当者に確認します。"


async def sample_answers(client: AsyncOpenAI, model: str, question: str, db: str, *, n: int = 3, **kw) -> dict:
    """Answer n times and measure agreement. No escalation decision here (see decide()).

    Confidence is the share of n sampled runs that return the same result set. With n=1 there is no
    agreement signal, so confidence is 1.0 when the run produced usable SQL and 0.0 otherwise.
    """
    if n <= 1:
        result, _ = await run_episode(client, model, question, db, **kw)
        conf = 1.0 if result.get("sql") else 0.0
    else:
        result = await run_voted(client, model, question, db, n, **kw)
        conf = result["vote_share"]
    return result | {"confidence": conf, "model": model,
                     "usage_by_model": {model: [result.get("input_tokens", 0), result.get("output_tokens", 0)]}}


def decide(result: dict, question: str, *, threshold: float = 1.0, guard: str = "mismatch",
           check: dict | None = None) -> dict:
    """Answer when confident and the 年度 guardrail passes; otherwise hand the question to an analyst.

    The unescalated answer is kept in auto_answer, and the guardrail verdict is kept even when the
    guardrail is off, so evaluations can score every threshold and guard mode offline.
    """
    check = check or calendar_check(question, result.get("sql"))
    blocked = guard_blocks(check["verdict"], guard)
    # no SQL, too little agreement, or the run stopped (max_steps) before writing an answer
    low_conf = (result.get("confidence", 0.0) < threshold - 1e-3 or not result.get("sql")
                or not result.get("finished", True))
    escalated = low_conf or blocked
    out = result | {"escalated": escalated, "auto_answer": result.get("auto_answer", result.get("answer", "")),
                    "guard_verdict": check["verdict"], "guard_blocked": blocked, "guard_mode": guard,
                    "escalation_reason": "low_confidence" if low_conf else ("calendar_guard" if blocked else None)}
    if escalated:
        out["answer"] = ESCALATION if low_conf else GUARD_ESCALATION
    return out


async def answer_with_policy(client: AsyncOpenAI, model: str, question: str, db: str, *, n: int = 3,
                             threshold: float = 1.0, guard: str = "mismatch", **kw) -> dict:
    """Selective prediction: sample n answers, then decide() whether to answer or escalate."""
    result = await sample_answers(client, model, question, db, n=n, **kw)
    return decide(result, question, threshold=threshold, guard=guard)


async def answer_cascade(tiers: list[tuple[str, dict]], question: str, db: str, *, threshold: float = 1.0,
                         guard: str = "mismatch", **draft_kw) -> dict:
    """Try each (name, model config) tier in order; escalate to an analyst only if every tier declines.

    A model config holds draft_answer's model arguments (model_name, base_url, project, api_key_env).
    Each tier runs through guarded_answer, so every tier's 年度 guardrail verdict is stored on its trace.
    Typical tiers: the cheap student first, then the large model. Token usage is summed per model, so
    cost per question counts every tier that ran.
    """
    usage: dict[str, list[int]] = {}
    out: dict = {}
    for name, cfg in tiers:
        out, _ = await guarded_answer(question, db, threshold=threshold, guard=guard, **cfg, **draft_kw)
        for m, (i, o) in out["usage_by_model"].items():
            u = usage.setdefault(m, [0, 0])
            u[0] += i
            u[1] += o
        if not out["escalated"]:
            return out | {"tier": name, "usage_by_model": usage}
    return out | {"tier": "analyst", "usage_by_model": usage}


async def answer_agreement(student: dict, large: dict, question: str, db: str, *, unanimous: bool = False,
                           large_threshold: float | None = 1.0, guard: str = "mismatch", **draft_kw) -> dict:
    """Cross-model safety gate: the student and the large model answer in parallel, each with its own samples and the
    年度 guardrail. Answer automatically when both final queries return the same rows (with unanimous: and each
    model's own samples all agreed); else when the large model alone is confident at large_threshold (None: never);
    else hand the question to an analyst. Two different models agreeing is stronger evidence than one model agreeing
    with itself, because their mistakes differ. gate_report.py replays the same rule on logged evaluations.

    student, large: draft_answer model arguments (model_name, base_url, project, api_key_env). The answer shown is
    the large model's; cost counts both models.
    """
    (s, _), (b, _) = await asyncio.gather(
        guarded_answer(question, db, threshold=1.0, guard=guard, **student, **draft_kw),
        guarded_answer(question, db, threshold=1.0 if large_threshold is None else large_threshold, guard=guard,
                       **large, **draft_kw))
    usage: dict[str, list[int]] = {}
    for r in (s, b):
        for m, (i, o) in r["usage_by_model"].items():
            u = usage.setdefault(m, [0, 0])
            u[0] += i
            u[1] += o
    sure = not unanimous or (s.get("confidence", 0.0) >= 1 - 1e-3 and b.get("confidence", 0.0) >= 1 - 1e-3)
    agreed = bool(s.get("sql") and b.get("sql")) and not (s["guard_blocked"] or b["guard_blocked"]) and sure \
        and s.get("finished", True) and b.get("finished", True) and results_agree(s.get("rows"), b.get("rows"))
    extra = {"usage_by_model": usage, "agreed": agreed, "student_sql": s.get("sql"),
             "student_confidence": s.get("confidence", 0.0), "student_guard_verdict": s.get("guard_verdict")}
    if agreed:
        return b | extra | {"tier": "agree", "escalated": False, "answer": b["auto_answer"], "escalation_reason": None}
    if large_threshold is not None and not b["escalated"]:
        return b | extra | {"tier": "large"}
    reason = "calendar_guard" if b["guard_blocked"] else "models_disagree"
    return b | extra | {"tier": "analyst", "escalated": True, "escalation_reason": reason,
                        "answer": GUARD_ESCALATION if reason == "calendar_guard" else DISAGREE_ESCALATION}


@weave.op
async def draft_answer(question: str, db: str, model_name: str, base_url: str, project: str | None = None,
                       api_key_env: str = "WANDB_API_KEY", n: int = 3, glossary: bool = False,
                       max_steps: int = 10, temperature: float = 0.0, agent_spans: bool = False,
                       extra_body: dict | None = None) -> dict:
    """The model's answer before any escalation decision; the guardrail scores this call."""
    client = make_client(base_url, api_key_env, project)
    kw = {"glossary": glossary, "max_steps": max_steps, "agent_spans": agent_spans,
          "provider_name": provider_for(base_url)}
    if extra_body:
        kw["extra_body"] = extra_body
    if n <= 1:
        kw["temperature"] = temperature
    return await sample_answers(client, model_name, question, db, n=n, **kw)


async def guarded_answer(question: str, db: str, *, threshold: float = 1.0, guard: str = "mismatch",
                         **draft_kw) -> tuple[dict, object]:
    """Weave guardrail pattern: run the draft op, apply the 年度 scorer to its call, then decide.

    The scorer result is stored on the draft call (visible and filterable in Weave). Returns
    (result, draft_call).
    """
    draft, call = await draft_answer.call(question=question, db=db, **draft_kw)
    if getattr(call, "exception", None):
        raise RuntimeError(call.exception)
    # Pass the question explicitly: without weave.init (offline tests) the call records no inputs.
    scored = await call.apply_scorer(CalendarGuardrail(mode=guard), additional_scorer_kwargs={"question": question})
    check = scored.result if isinstance(scored.result, dict) and "verdict" in scored.result else None
    return decide(draft, question, threshold=threshold, guard=guard, check=check), call


class SqlAgent(weave.Model):
    """The agent as a versioned Weave Model, so each evaluation records the exact config used."""
    model_name: str
    base_url: str
    api_key_env: str = "WANDB_API_KEY"
    project: str | None = None
    glossary: bool = False
    max_steps: int = 10
    temperature: float = 0.0
    vote_n: int = 3              # samples per question; their agreement is the confidence signal
    escalate_threshold: float = 1.0  # with 3 samples: 1.0 = all agree, 0.6 = majority
    guard: str = "mismatch"      # 年度 guardrail: off | mismatch | strict (see calendar_guard.py)
    extra_body: dict | None = None  # extra request fields, e.g. {"chat_template_kwargs": {"enable_thinking": True}}

    @weave.op
    async def predict(self, question: str, db: str) -> dict:
        result, _ = await guarded_answer(
            question, db, threshold=self.escalate_threshold, guard=self.guard, model_name=self.model_name,
            base_url=self.base_url, project=self.project, api_key_env=self.api_key_env, n=self.vote_n,
            glossary=self.glossary, max_steps=self.max_steps, temperature=self.temperature,
            extra_body=self.extra_body)
        return result
