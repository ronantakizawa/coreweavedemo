"""Offline checks for the agent: the 年度 guardrail, voting, retries, Weave paths and pricing. No API key or network
needed.

Run: python tests/test_agent.py
A fake OpenAI client replays a fixed tool-calling episode (list_tables -> run_sql -> answer) with the SQL
we choose, so the agent, voting and guardrail code run exactly as they do against a real model.

What it protects, the safety logic the demo rests on: how the guardrail reads dates (and no false alarms on gold
queries), a confident but wrong answer escalated by the guardrail alone, era years (令和) reaching the model as Western
years and checked by the guardrail, voting when samples fail or order columns
differently, empty replies asked again, unfinished runs escalated, the Weave guardrail pattern, tool calls recovered
from text, prices, and the spans Agent Lens reads; and the Claude Code runner (claude_code_agent.py), with a fake
claude CLI. Tests that go through make_client swap A.make_client for a fake and put it back in finally.
Needs the question splits and databases in data/ (make data).
"""
import asyncio
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from openai.types.chat import ChatCompletion  # noqa: E402

import ja_sql.agent as A  # noqa: E402
from ja_sql.calendar_guard import calendar_check  # noqa: E402
from ja_sql.models import load_prices, lora_artifact, price_for  # noqa: E402
from ja_sql.scorers import execution_accuracy  # noqa: E402


def load(split: str) -> list[dict]:
    """A question split from data/: one dict per question, with its gold SQL."""
    return [json.loads(line) for line in open(ROOT / "data" / f"{split}.jsonl", encoding="utf-8")]


# The first 年度 (fiscal-year) question of the factory test set
ROW = next(r for r in load("factory_eval") if r["category"] == "fiscal_year")
# The classic misreading: 「YYYY年度」 read as the calendar year.
WRONG_SQL = ROW["gold_sql"].replace("-04-01", "-01-01").replace("-03-31", "-12-31")


class FakeEpisode:
    """One scripted episode: list_tables, then run_sql(sql), then a final answer quoting the result."""

    def __init__(self, sql: str):
        self.sql, self.n = sql, 0

    async def create(self, **kw):
        """The episode's next reply, as a real ChatCompletion: the agent reads it exactly as it reads an API reply."""
        self.n += 1
        if self.n == 1:
            msg, fr = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "list_tables", "arguments": "{}"}}]}, "tool_calls"
        elif self.n == 2:
            msg, fr = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c2", "type": "function", "function": {
                    "name": "run_sql", "arguments": json.dumps({"sql": self.sql}, ensure_ascii=False)}}]}, "tool_calls"
        else:
            # the answer quotes the first value of the run_sql result the agent sent back, then the SQL in a sql
            # block, as the system prompt asks
            result = json.loads([m for m in kw["messages"] if m["role"] == "tool"][-1]["content"])
            msg, fr = {"role": "assistant", "content": f"合計は {result['rows'][0][0]} です。\n```sql\n{self.sql}\n```"}, "stop"
        # token counts give the usage and cost code something to add up
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
            "choices": [{"index": 0, "finish_reason": fr, "message": msg}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})


class FakeClient:
    """Looks like AsyncOpenAI to the agent; one FakeEpisode per episode (each has its own messages list).

    Episodes are matched to their messages list by identity, and the list is kept referenced: keying by
    id() alone breaks when a finished episode's list is freed and a new list reuses its address.
    """

    def __init__(self, sql: str):
        # chat and completions point back to this object, so client.chat.completions.create(...) reaches create()
        self.sql, self.chat, self.completions, self.episodes = sql, self, self, []

    async def create(self, **kw):
        # the n samples run at once, each with its own messages list: find this list's episode, or start one
        msgs = kw["messages"]
        episode = next((ep for m, ep in self.episodes if m is msgs), None)
        if episode is None:
            episode = FakeEpisode(self.sql)
            self.episodes.append((msgs, episode))
        return await episode.create(**kw)


def patch_clients(sql_by_base_url: dict[str, str]):
    """Make make_client return a fake whose SQL depends on the base URL (one URL per model).

    draft_answer looks make_client up in ja_sql.agent each time it runs, so the swap reaches every call that follows.
    """
    A.make_client = lambda base_url, *a, **k: FakeClient(sql_by_base_url[base_url])


def test_guard_bounds():
    """Bound semantics: a month bound on full dates drops that month; ranges, open bounds and several years are
    n/a; months and days are checked."""
    fy = "2025年度の不良数の合計は？"
    # (question, SQL, verdict). Against full dates a month or year upper bound leaves out its own month or year:
    # BETWEEN '2025-04' AND '2026-03' drops March 2026, and BETWEEN '2025' AND '2026' covers exactly 2025
    cases = [(fy, "SELECT 1 FROM t WHERE d BETWEEN '2025-04' AND '2026-03'", "mismatch"),
             (fy, "SELECT 1 FROM t WHERE strftime('%Y-%m', d) BETWEEN '2025-04' AND '2026-03'", "ok"),
             (fy, "SELECT 1 FROM t WHERE d >= '2025-04-01' AND d < '2026-04-01'", "ok"),
             (fy, "SELECT 1 FROM t WHERE d >= '2025-04-01' AND d <= '2026-04-01'", "mismatch"),  # takes in April 1
             (fy, "SELECT 1 FROM t WHERE d >= '2025-04-01'", "mismatch"),  # no end bound
             ("2025年の生産数は？", "SELECT 1 FROM t WHERE d BETWEEN '2025' AND '2026'", "ok"),
             ("2019年9月の資金は？", "SELECT 1 FROM t WHERE d BETWEEN '2019-09-01' AND '2019-09-30'", "ok"),
             ("2019年9月の資金は？", "SELECT 1 FROM t WHERE strftime('%Y', d) = '2019'", "mismatch"),
             ("2019年8月20日の費用は？", "SELECT 1 FROM t WHERE d = '2019-08-20'", "ok"),
             ("1995年から2000年までの口座は？", "SELECT 1 FROM t WHERE d >= '1995-01-01'", "n/a"),
             ("1992年以降の患者は？", "SELECT 1 FROM t WHERE d >= '1993-01-01'", "n/a"),
             ("2010年と2011年の比率は？", "SELECT 1 FROM t WHERE d = '2010'", "n/a")]
    for q, sql, want in cases:
        assert calendar_check(q, sql)["verdict"] == want, (q, sql, calendar_check(q, sql))
    print(f"guardrail: {len(cases)} bound and question cases right (a month bound on full dates drops the month)")


def test_guard_no_false_alarms():
    """Every gold query of the factory and logistics splits passes the guardrail: a false alarm sends a right answer
    to an analyst."""
    n = 0
    for split in ("factory_eval", "factory_traffic", "logistics_train", "logistics_val"):
        for r in load(split):
            assert calendar_check(r["question"], r["gold_sql"])["verdict"] == "ok", r["question"]
            n += 1
    print(f"guardrail: 0 false alarms on {n} gold queries")


async def test_confident_but_wrong():
    """All 3 samples agree on the calendar-year range: confidence 1.0, wrong. Only the guard escalates it."""
    for mode in ("off", "mismatch"):
        # the fake client passed in directly (no make_client): the same 3 samples, guard off, then on
        res = await A.answer_with_policy(FakeClient(WRONG_SQL), "m", ROW["question"], ROW["db"], n=3, guard=mode)
        correct = execution_accuracy(res, ROW["gold_sql"], ROW["ordered"], ROW["db"])["correct"]
        print(f"guard={mode}: confidence={res['confidence']} verdict={res['guard_verdict']} "
              f"escalated={res['escalated']} reason={res['escalation_reason']} correct_if_answered={correct}")
        assert res["confidence"] == 1.0 and res["guard_verdict"] == "mismatch" and not correct
        assert res["escalated"] == (mode == "mismatch")


async def test_era_years_reach_the_model_as_western():
    """The same question with its year as 令和: the model reads the Western year (wareki.to_western), and the
    guardrail checks the period the era year names (right SQL ok, the calendar-year misreading escalated)."""
    era_q = re.sub(r"(\d{4})年度", lambda m: f"令和{int(m[1]) - 2018}年度", ROW["question"], count=1)
    assert era_q != ROW["question"] and "令和" in era_q
    seen = []

    class Recording(FakeClient):
        async def create(self, **kw):
            seen.append(next(m["content"] for m in kw["messages"] if m["role"] == "user"))
            return await super().create(**kw)

    res = await A.answer_with_policy(Recording(ROW["gold_sql"]), "m", era_q, ROW["db"], n=3)
    assert seen and set(seen) == {ROW["question"]}, set(seen)  # every model call: the Western question
    assert res["guard_verdict"] == "ok" and not res["escalated"], res
    res = await A.answer_with_policy(FakeClient(WRONG_SQL), "m", era_q, ROW["db"], n=3)
    assert res["guard_verdict"] == "mismatch" and res["escalated"], res
    print(f"era years: the model read {ROW['question']!r} for {era_q!r}; the guardrail checked its period")


class MixedClient(FakeClient):
    """Each new episode takes the next entry of `plan`: a SQL string, or an exception to raise (a failed sample)."""

    def __init__(self, plan: list):
        super().__init__("")
        self.plan = list(plan)

    async def create(self, **kw):
        msgs = kw["messages"]
        episode = next((ep for m, ep in self.episodes if m is msgs), None)
        if episode is None:
            nxt = self.plan.pop(0)
            if isinstance(nxt, Exception):  # the sample fails on its first call, as an API error would
                raise nxt
            episode = FakeEpisode(nxt)
            self.episodes.append((msgs, episode))
        return await episode.create(**kw)


async def test_voting_robustness():
    """One failed sample costs a vote, not the question; column order doesn't split votes (same rule as the gate);
    arguments that aren't a JSON object come back as a tool error."""
    gold = ROW["gold_sql"]  # SELECT SUM(f."不良数") ...
    # the same two columns, in two orders
    two_cols = gold.replace('SELECT SUM(f."不良数")', 'SELECT SUM(f."不良数"), COUNT(*)', 1)
    swapped = gold.replace('SELECT SUM(f."不良数")', 'SELECT COUNT(*), SUM(f."不良数")', 1)
    assert two_cols != gold and swapped != gold
    # one of 3 samples fails: counted, and the 2 that answer give a vote share of 2/3
    res = await A.run_voted(MixedClient([gold, RuntimeError("context overflow"), gold]), "m", ROW["question"], ROW["db"], 3)
    assert res["failed_samples"] == 1 and abs(res["vote_share"] - 2 / 3) < 1e-9, res["vote_share"]
    res = await A.run_voted(MixedClient([two_cols, swapped, two_cols]), "m", ROW["question"], ROW["db"], 3)
    assert res["vote_share"] == 1.0, res["vote_share"]
    # every sample fails: run_voted raises the first error instead of returning an empty answer
    try:
        await A.run_voted(MixedClient([RuntimeError("down")] * 3), "m", ROW["question"], ROW["db"], 3)
        raise AssertionError("all samples failed: expected the error")
    except RuntimeError:
        pass
    # a JSON list instead of an object: an error message for the model, not a crash
    text, info = A.execute_tool(A.db_path(ROW["db"]), "run_sql", '["SELECT 1"]')
    assert info["error"] and "JSON object" in text
    print("voting: a failed sample costs a vote; column order doesn't split votes; list arguments -> tool error")


class EmptyFirst(FakeEpisode):
    """The scripted episode, after `empties` replies with neither text nor a tool call: what gpt-oss-120b on
    Serverless Inference sends when its server fails to parse a tool call (the call is left in the reasoning)."""

    def __init__(self, sql: str, empties: int):
        super().__init__(sql)
        # it is its own client: run_episode calls client.chat.completions.create(...)
        self.empties, self.chat, self.completions = empties, self, self

    async def create(self, **kw):
        if self.empties:
            self.empties -= 1
            # no content and no tool call; the call the model meant sits in the reasoning field
            return ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": None, "reasoning": "... to=functions.list_tables"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})
        return await super().create(**kw)


async def test_empty_reply_retry():
    """A reply with neither a tool call nor text is asked again, not taken as the final answer, and counted."""
    # one empty reply: asked again, then the usual 3 steps (list_tables, run_sql, answer)
    res, _ = await A.run_episode(EmptyFirst(ROW["gold_sql"], 1), "m", ROW["question"], ROW["db"])
    assert res["finished"] and res["sql"] and res["empty_replies"] == 1 and res["steps"] == 3, res
    # always empty: step 1 gives up after 1 + EMPTY_REPLY_RETRIES tries, with no answer
    res, _ = await A.run_episode(EmptyFirst(ROW["gold_sql"], 99), "m", ROW["question"], ROW["db"])
    assert not res["finished"] and res["empty_replies"] == 1 + A.EMPTY_REPLY_RETRIES and res["steps"] == 1, res
    print("empty replies: asked again and counted; still empty after the retries -> unfinished")


def test_unfinished_and_ties():
    """A run that stopped without an answer is escalated; threshold ties go to fewer wrong answers."""
    from ja_sql.business import answers, choose
    done = {"sql": ROW["gold_sql"], "confidence": 1.0, "finished": True, "answer": "ok"}
    assert not A.decide(done, ROW["question"])["escalated"]
    out = A.decide(done | {"finished": False, "answer": ""}, ROW["question"])
    assert out["escalated"] and out["escalation_reason"] == "low_confidence"
    assert not answers({"sql": "x", "confidence": 1.0, "finished": False, "guard_verdict": "ok"}, 1.0)
    assert answers({"sql": "x", "confidence": 1.0, "guard_verdict": "ok"}, 1.0)  # older records: no field
    # two thresholds with the same automation: the one with fewer wrong answers wins
    curve = [{"threshold": 0.33, "automation_rate": 0.9, "wrong_rate": 0.01, "escalation_rate": 0.09},
             {"threshold": 0.67, "automation_rate": 0.9, "wrong_rate": 0.0, "escalation_rate": 0.1}]
    assert choose(curve, 0.01)["threshold"] == 0.67
    print("decide: unfinished runs escalate; choose(): ties go to fewer wrong answers")


async def test_weave_paths():
    """The Weave guardrail pattern (op.call + apply_scorer) and SqlAgent.predict, without weave.init."""
    orig = A.make_client
    try:
        # guarded_answer: the draft op run with .call(), the 年度 scorer applied to that call, then decide()
        patch_clients({"http://x": WRONG_SQL})
        res, call = await A.guarded_answer(ROW["question"], ROW["db"], model_name="m", base_url="http://x", n=3)
        print("guarded_answer:", res["guard_verdict"], "escalated", res["escalated"], type(call).__name__)
        assert res["escalated"] and res["escalation_reason"] == "calendar_guard"
        # SqlAgent: the weave.Model the evaluations run, on the gold SQL
        patch_clients({"http://x": ROW["gold_sql"]})
        out = await A.SqlAgent(model_name="m", base_url="http://x").predict(question=ROW["question"], db=ROW["db"])
        print("SqlAgent.predict(gold):", out["guard_verdict"], "escalated", out["escalated"])
        assert out["guard_verdict"] == "ok" and not out["escalated"]
    finally:
        A.make_client = orig


def test_recover_tool_calls():
    """Tool calls written as text are recovered only when they name one of our tools."""
    rec = A.recover_tool_calls
    # recovered: a call inside a garbled tag, arguments written as a JSON string, two calls in one reply
    garbled = rec('xon {"name": "get_schema", "arguments": {"table": "製品"}} </tool_call>', 2)
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in garbled] == \
        [("get_schema", {"table": "製品"})]
    as_string = rec('<tool_call>{"name": "run_sql", "arguments": "{\\"sql\\": \\"SELECT 1\\"}"}</tool_call>', 3)
    assert json.loads(as_string[0]["function"]["arguments"]) == {"sql": "SELECT 1"}
    assert len(rec('{"name": "get_schema", "arguments": {"table": "a"}} {"name": "get_schema", "arguments": {}}', 1)) == 2
    # not calls: an answer whose SQL holds braces, a tool we don't have, a JSON answer, an empty reply
    for text in ('結果は 1234 です。\n```sql\nSELECT 1 WHERE x = \'{a}\'\n```', '{"name": "drop_table", "arguments": {}}',
                 '回答: {"total": 5}', ""):
        assert rec(text, 1) == [], text
    print("recover_tool_calls: garbled and string-encoded calls recovered; answers and unknown tools ignored")


def test_prices():
    """The per-token prices (prices.json) behind every cost figure; a trained LoRA is priced as its base model."""
    prices = load_prices()
    assert not any(k.startswith("_") for k in prices), "metadata keys must not be read as models"
    assert price_for("openai/gpt-oss-120b", prices) == [0.03, 0.17]
    # A trained LoRA is billed at Serverless Inference rates: priced as its base model (the student, Qwen3.8-27B).
    assert price_for("wandb-artifact:///team/ja-text2sql/ja-sql-qwen38-27b:step1", prices) == prices["Qwen/Qwen3.8-27B"]
    assert price_for("unknown/model", prices) is None
    # A W&B run config can't hold a wandb-artifact:// string (W&B resolves it, and crashed on this form on Dec 10):
    # run_eval records the LoRA by its Artifact path instead
    assert lora_artifact("wandb-artifact:///team/ja-text2sql/ja-sql-qwen38-27b:step1") == "team/ja-text2sql/ja-sql-qwen38-27b:step1"
    assert lora_artifact("Qwen/Qwen3.8-27B") is None
    print(f"prices: {len(prices)} models; trained LoRA priced as its base model")


def test_span_messages_and_provider():
    """Model-call spans carry the conversation in GenAI form (Agent Lens requires messages on every model call)."""
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "質問"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": '{"sql": "SELECT 1"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"rows": [[1]]}'},
            {"role": "assistant", "content": "1 です。"}]
    out = A.span_messages(msgs)
    assert [m.role for m in out] == ["user", "assistant", "tool", "assistant"]  # system goes to system_instructions
    call = out[1].parts[0]
    assert (call.name, call.id, call.arguments) == ("run_sql", "c1", '{"sql": "SELECT 1"}')
    assert out[2].parts[0].id == "c1" and out[3].content == "1 です。" and out[0].content == "質問"
    assert A.provider_for("https://api.inference.wandb.ai/v1") == "wandb"
    assert A.provider_for("https://api.openai.com/v1") == "openai"
    assert A.provider_for("http://localhost:8000/v1") == "localhost"  # any other server: its host name
    print("span_messages: user/assistant tool calls/tool results in GenAI form; providers by endpoint")


# A stand-in for the claude CLI in headless mode, for test_claude_code. Like claude -p, it reads the question on
# stdin and starts the MCP server named in --mcp-config. It then calls list_tables and run_sql(FAKE_CLAUDE_SQL) through
# that server, the real tools on the real database, and prints stream-json events shaped like Claude Code's.
# FAKE_CLAUDE_MODE picks the ending: an answer, a reply cut off by the output budget, the step limit, or a failed
# login. Each call appends its command line, environment variable names and question to FAKE_CLAUDE_ARGS.
FAKE_CLAUDE = r"""
import json, os, subprocess, sys
args, question, mode = sys.argv[1:], sys.stdin.read(), os.environ.get("FAKE_CLAUDE_MODE", "answer")
with open(os.environ["FAKE_CLAUDE_ARGS"], "a", encoding="utf-8") as f:
    f.write(json.dumps({"args": args, "env": sorted(os.environ), "question": question}, ensure_ascii=False) + "\n")
server = json.loads(args[args.index("--mcp-config") + 1])["mcpServers"]["jasql"]
mcp = subprocess.Popen([server["command"], *server["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       env={**os.environ, **server["env"]}, text=True, encoding="utf-8")
def rpc(i, method, params):
    mcp.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n")
    mcp.stdin.flush()
    return json.loads(mcp.stdout.readline())["result"]
rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "fake", "version": "0"}})
assert [t["name"] for t in rpc(2, "tools/list", {})["tools"]] == ["list_tables", "get_schema", "run_sql"]
rpc(3, "tools/call", {"name": "list_tables", "arguments": {}})
rpc(4, "tools/call", {"name": "run_sql", "arguments": {"sql": os.environ["FAKE_CLAUDE_SQL"]}})
mcp.stdin.close()
mcp.wait()
def msg(i, model="claude-haiku-5-5", **kw):
    return {"type": "assistant", "message": {"id": f"msg_{i}", "model": model, "content": []}, **kw}
usage = {"input_tokens": 10, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 50}
events = [{"type": "system", "subtype": "init"}, msg(1), msg(1), msg(2)]  # two events of one call count once
if mode == "answer":
    events += [msg(3), {"type": "result", "subtype": "success", "is_error": False, "result": "答えです。", "usage": usage}]
elif mode == "cut_off":
    events += [msg(3), msg(4, "<synthetic>", error="max_output_tokens"),
               {"type": "result", "subtype": "success", "is_error": True, "result": "API Error: ...", "usage": usage}]
elif mode == "max_turns":
    events += [{"type": "result", "subtype": "error_max_turns", "is_error": True, "usage": usage}]
else:  # a failed login
    events += [msg(3, "<synthetic>", error="authentication_failed"),
               {"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in", "usage": {}}]
for e in events:
    print(json.dumps(e, ensure_ascii=False))
"""


async def test_claude_code():
    """The Claude Code runner: the same result dict as the open models' loop, our prompt and tools only, no API key
    or temperature reaching the session, and its endings (answer, cut off, step limit, failure) counted as the
    harness counts them."""
    import tempfile
    from ja_sql import claude_code_agent as C
    from ja_sql.sqlcheck import run_sql
    gold = ROW["gold_sql"]
    tmp = Path(tempfile.mkdtemp())
    (tmp / "claude.py").write_text(FAKE_CLAUDE, encoding="utf-8")
    assert A.provider_for("claude-code") == "claude-code"
    # The sessions' environment: no API key (.env may set ANTHROPIC_API_KEY), nothing of a Claude Code session this
    # runs inside, and the output budget
    which, os.environ["ANTHROPIC_API_KEY"], os.environ["CLAUDECODE"] = C.shutil.which, "sk-test", "1"
    try:
        C.shutil.which = lambda name: "/bin/claude"  # make_client needs claude on PATH; CI has none
        env = A.make_client("claude-code").env
    finally:
        C.shutil.which = which
        del os.environ["ANTHROPIC_API_KEY"], os.environ["CLAUDECODE"]
    assert [k for k in env if k.startswith(("ANTHROPIC", "CLAUDE"))] == ["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]
    log = tmp / "args.jsonl"

    def client(mode="answer"):
        return C.ClaudeCode([sys.executable, str(tmp / "claude.py")],
                            env | {"FAKE_CLAUDE_ARGS": str(log), "FAKE_CLAUDE_SQL": gold, "FAKE_CLAUDE_MODE": mode})

    kw = {"glossary": True, "provider_name": "claude-code", "extra_body": {"effort": "medium"}}
    res, calls = await A.run_episode(client(), "claude-haiku-5-5", ROW["question"], ROW["db"], temperature=0.7, **kw)
    open_res, _ = await A.run_episode(FakeClient(gold), "m", ROW["question"], ROW["db"])
    assert res.keys() == open_res.keys(), res.keys() ^ open_res.keys()
    assert res["finished"] and res["sql"] == gold and res["rows"] == run_sql(A.db_path(ROW["db"]), gold)[0]
    assert (res["steps"], res["tool_calls"], res["truncated"]) == (3, 2, 0), res
    assert (res["input_tokens"], res["output_tokens"]) == (1110, 50)  # cached input counts, at list price
    assert [c["tool"] for c in calls] == ["list_tables", "run_sql"]
    seen = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    args = seen["args"]
    assert args[args.index("--system-prompt") + 1] == A.SYSTEM + A.GLOSSARY and seen["question"] == ROW["question"]
    assert args[args.index("--tools") + 1] == "" and args[args.index("--max-turns") + 1] == "10"
    assert args[args.index("--effort") + 1] == "medium" and "--temperature" not in args
    assert args[args.index("--allowedTools") + 1] == "mcp__jasql__list_tables,mcp__jasql__get_schema,mcp__jasql__run_sql"
    assert not [k for k in seen["env"] if k.startswith("ANTHROPIC")]
    # the 3-sample vote: three independent sessions that agree
    vote = await A.run_voted(client(), "claude-haiku-5-5", ROW["question"], ROW["db"], 3, **kw)
    assert vote["vote_share"] == 1.0 and vote["failed_samples"] == 0 and vote["input_tokens"] == 3 * 1110, vote
    # a reply cut off by the output budget, and the step limit: unfinished, but the SQL that ran still votes
    res, _ = await A.run_episode(client("cut_off"), "claude-haiku-5-5", ROW["question"], ROW["db"], **kw)
    assert not res["finished"] and res["truncated"] == 1 and res["sql"] == gold and res["steps"] == 3, res
    res, _ = await A.run_episode(client("max_turns"), "claude-haiku-5-5", ROW["question"], ROW["db"], **kw)
    assert not res["finished"] and res["truncated"] == 0 and res["sql"] == gold, res
    # any other error fails the sample: the vote counts it, and raises when every sample fails
    try:
        await A.run_voted(client("login"), "claude-haiku-5-5", ROW["question"], ROW["db"], 3, **kw)
        raise AssertionError("every session failed: expected the error")
    except RuntimeError as e:
        assert "authentication_failed" in str(e), e
    print("claude code: same result dict; our prompt and tools only; no API key or temperature; cut off, step limit "
          "and failures counted")


async def main():
    """Every test in one event loop: the async ones are awaited, the others called."""
    test_guard_no_false_alarms()
    test_guard_bounds()
    test_recover_tool_calls()
    test_prices()
    test_span_messages_and_provider()
    await test_confident_but_wrong()
    await test_era_years_reach_the_model_as_western()
    await test_voting_robustness()
    await test_empty_reply_retry()
    test_unfinished_and_ties()
    await test_weave_paths()
    await test_claude_code()
    print("ALL OFFLINE TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
