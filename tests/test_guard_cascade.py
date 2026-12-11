"""Offline checks for the 年度 guardrail, the cascade and pricing. No API key or network needed.

Run: python tests/test_guard_cascade.py
A fake OpenAI client replays a fixed tool-calling episode (list_tables -> run_sql -> answer) with the SQL
we choose, so the agent, voting, guardrail and cascade code run exactly as they do against a real model.
"""
import asyncio
import json
import os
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
    return [json.loads(line) for line in open(ROOT / "data" / f"{split}.jsonl", encoding="utf-8")]


ROW = next(r for r in load("factory_eval") if r["category"] == "fiscal_year")
# The classic misreading: 「YYYY年度」 read as the calendar year.
WRONG_SQL = ROW["gold_sql"].replace("-04-01", "-01-01").replace("-03-31", "-12-31")


class FakeEpisode:
    """One scripted episode: list_tables, then run_sql(sql), then a final answer quoting the result."""

    def __init__(self, sql: str):
        self.sql, self.n = sql, 0

    async def create(self, **kw):
        self.n += 1
        if self.n == 1:
            msg, fr = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "list_tables", "arguments": "{}"}}]}, "tool_calls"
        elif self.n == 2:
            msg, fr = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c2", "type": "function", "function": {
                    "name": "run_sql", "arguments": json.dumps({"sql": self.sql}, ensure_ascii=False)}}]}, "tool_calls"
        else:
            result = json.loads([m for m in kw["messages"] if m["role"] == "tool"][-1]["content"])
            msg, fr = {"role": "assistant", "content": f"合計は {result['rows'][0][0]} です。\n```sql\n{self.sql}\n```"}, "stop"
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
        self.sql, self.chat, self.completions, self.episodes = sql, self, self, []

    async def create(self, **kw):
        msgs = kw["messages"]
        episode = next((ep for m, ep in self.episodes if m is msgs), None)
        if episode is None:
            episode = FakeEpisode(self.sql)
            self.episodes.append((msgs, episode))
        return await episode.create(**kw)


def patch_clients(sql_by_base_url: dict[str, str]):
    """Make make_client return a fake whose SQL depends on the base URL (one URL per cascade tier)."""
    A.make_client = lambda base_url, *a, **k: FakeClient(sql_by_base_url[base_url])


def test_guard_bounds():
    """Bound semantics: a month bound on full dates drops that month; ranges, open bounds and several years are
    n/a; months and days are checked."""
    fy = "2025年度の不良数の合計は？"
    cases = [(fy, "SELECT 1 FROM t WHERE d BETWEEN '2025-04' AND '2026-03'", "mismatch"),
             (fy, "SELECT 1 FROM t WHERE strftime('%Y-%m', d) BETWEEN '2025-04' AND '2026-03'", "ok"),
             (fy, "SELECT 1 FROM t WHERE d >= '2025-04-01' AND d < '2026-04-01'", "ok"),
             (fy, "SELECT 1 FROM t WHERE d >= '2025-04-01' AND d <= '2026-04-01'", "mismatch"),
             (fy, "SELECT 1 FROM t WHERE d >= '2025-04-01'", "mismatch"),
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
    n = 0
    for split in ("factory_eval", "factory_traffic", "logistics_train", "logistics_val"):
        for r in load(split):
            assert calendar_check(r["question"], r["gold_sql"])["verdict"] == "ok", r["question"]
            n += 1
    print(f"guardrail: 0 false alarms on {n} gold queries")


async def test_confident_but_wrong():
    """All 3 samples agree on the calendar-year range: confidence 1.0, wrong. Only the guard escalates it."""
    for mode in ("off", "mismatch"):
        res = await A.answer_with_policy(FakeClient(WRONG_SQL), "m", ROW["question"], ROW["db"], n=3, guard=mode)
        correct = execution_accuracy(res, ROW["gold_sql"], ROW["ordered"], ROW["db"])["correct"]
        print(f"guard={mode}: confidence={res['confidence']} verdict={res['guard_verdict']} "
              f"escalated={res['escalated']} reason={res['escalation_reason']} correct_if_answered={correct}")
        assert res["confidence"] == 1.0 and res["guard_verdict"] == "mismatch" and not correct
        assert res["escalated"] == (mode == "mismatch")


async def test_cascade():
    """Live cascade through guarded_answer: a blocked student falls through to the large model, then an analyst."""
    tiers = [("student", {"model_name": "s", "base_url": "http://student"}),
             ("large", {"model_name": "t", "base_url": "http://large"})]
    orig = A.make_client
    try:
        patch_clients({"http://student": WRONG_SQL, "http://large": ROW["gold_sql"]})
        res = await A.answer_cascade(tiers, ROW["question"], ROW["db"], n=3)
        print("cascade: tier", res["tier"], "| usage", res["usage_by_model"], "| escalated", res["escalated"])
        assert res["tier"] == "large" and set(res["usage_by_model"]) == {"s", "t"} and not res["escalated"]
        patch_clients({"http://student": WRONG_SQL, "http://large": WRONG_SQL})
        res = await A.answer_cascade(tiers, ROW["question"], ROW["db"], n=3)
        print("cascade, both tiers blocked ->", res["tier"], res["answer"][:24])
        assert res["tier"] == "analyst" and res["escalated"]
    finally:
        A.make_client = orig


async def test_agreement():
    """Live cross-model gate: same rows -> answered; different rows -> the large model alone or an analyst."""
    s_cfg, l_cfg = {"model_name": "s", "base_url": "http://student"}, {"model_name": "t", "base_url": "http://large"}
    other = ROW["gold_sql"].replace("SELECT SUM(", "SELECT COUNT(", 1)  # same period, a different number
    assert other != ROW["gold_sql"]
    orig = A.make_client
    try:
        patch_clients({"http://student": ROW["gold_sql"], "http://large": ROW["gold_sql"]})
        res = await A.answer_agreement(s_cfg, l_cfg, ROW["question"], ROW["db"], n=3, large_threshold=None)
        assert res["tier"] == "agree" and res["agreed"] and not res["escalated"] and set(res["usage_by_model"]) == {"s", "t"}
        patch_clients({"http://student": other, "http://large": ROW["gold_sql"]})
        res = await A.answer_agreement(s_cfg, l_cfg, ROW["question"], ROW["db"], n=3, large_threshold=1.0)
        assert res["tier"] == "large" and not res["agreed"] and not res["escalated"]
        res = await A.answer_agreement(s_cfg, l_cfg, ROW["question"], ROW["db"], n=3, large_threshold=None)
        assert res["tier"] == "analyst" and res["escalation_reason"] == "models_disagree" and res["escalated"]
        assert res["answer"] == A.DISAGREE_ESCALATION
        # both make the same 年度 mistake: they agree, but the guardrail blocks it
        patch_clients({"http://student": WRONG_SQL, "http://large": WRONG_SQL})
        res = await A.answer_agreement(s_cfg, l_cfg, ROW["question"], ROW["db"], n=3, large_threshold=1.0)
        assert res["tier"] == "analyst" and res["escalation_reason"] == "calendar_guard" and not res["agreed"]
        print("agreement gate: agree / large alone / disagree -> analyst / shared 年度 mistake blocked")
    finally:
        A.make_client = orig


def test_agreement_records():
    """Offline replay of the gate: tiers, correctness of the shown (large) answer, and cost of both models."""
    from ja_sql.business import agreement_records, decided_measures
    def rec(i, correct, conf=1.0, sql="SELECT 1", cost=0.001, verdict="ok"):
        return {"id": i, "correct": correct, "confidence": conf, "sql": sql, "cost_usd": cost, "guard_verdict": verdict}
    student = [rec("a", True), rec("b", False), rec("c", True, conf=2 / 3), rec("d", True), rec("e", False)]
    large = [rec("a", True), rec("b", True), rec("c", True), rec("d", False, verdict="mismatch"), rec("e", False, conf=1 / 3)]
    agree = {"a": True, "b": False, "c": True, "d": True, "e": False}
    r = {x["id"]: x for x in agreement_records(student, large, agree, large_threshold=1.0)}
    assert [r[k]["tier"] for k in "abcde"] == ["agree", "large", "agree", "analyst", "analyst"]
    assert r["a"]["cost_usd"] == 0.002 and r["d"]["escalated"]
    u = {x["id"]: x["tier"] for x in agreement_records(student, large, agree, unanimous=True)}
    assert u == {"a": "agree", "b": "analyst", "c": "analyst", "d": "analyst", "e": "analyst"}
    m = decided_measures(list(r.values()), 0.01)
    assert m["automation_rate"] == 3 / 5 and m["wrong_rate"] == 0 and m["escalation_rate"] == 2 / 5
    print("agreement_records: tiers, unanimous rule, decided measures")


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
            if isinstance(nxt, Exception):
                raise nxt
            episode = FakeEpisode(nxt)
            self.episodes.append((msgs, episode))
        return await episode.create(**kw)


async def test_voting_robustness():
    """One failed sample costs a vote, not the question; column order doesn't split votes (same rule as the gate);
    arguments that aren't a JSON object come back as a tool error."""
    gold = ROW["gold_sql"]  # SELECT SUM(f."不良数") ...
    two_cols = gold.replace('SELECT SUM(f."不良数")', 'SELECT SUM(f."不良数"), COUNT(*)', 1)
    swapped = gold.replace('SELECT SUM(f."不良数")', 'SELECT COUNT(*), SUM(f."不良数")', 1)
    assert two_cols != gold and swapped != gold
    res = await A.run_voted(MixedClient([gold, RuntimeError("context overflow"), gold]), "m", ROW["question"], ROW["db"], 3)
    assert res["failed_samples"] == 1 and abs(res["vote_share"] - 2 / 3) < 1e-9, res["vote_share"]
    res = await A.run_voted(MixedClient([two_cols, swapped, two_cols]), "m", ROW["question"], ROW["db"], 3)
    assert res["vote_share"] == 1.0, res["vote_share"]
    try:
        await A.run_voted(MixedClient([RuntimeError("down")] * 3), "m", ROW["question"], ROW["db"], 3)
        raise AssertionError("all samples failed: expected the error")
    except RuntimeError:
        pass
    text, info = A.execute_tool(A.db_path(ROW["db"]), "run_sql", '["SELECT 1"]')
    assert info["error"] and "JSON object" in text
    print("voting: a failed sample costs a vote; column order doesn't split votes; list arguments -> tool error")


class EmptyFirst(FakeEpisode):
    """The scripted episode, after `empties` replies with neither text nor a tool call: what gpt-oss-120b on
    Serverless Inference sends when its server fails to parse a tool call (the call is left in the reasoning)."""

    def __init__(self, sql: str, empties: int):
        super().__init__(sql)
        self.empties, self.chat, self.completions = empties, self, self

    async def create(self, **kw):
        if self.empties:
            self.empties -= 1
            return ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": None, "reasoning": "... to=functions.list_tables"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})
        return await super().create(**kw)


async def test_empty_reply_retry():
    """A reply with neither a tool call nor text is asked again, not taken as the final answer, and counted."""
    res, _ = await A.run_episode(EmptyFirst(ROW["gold_sql"], 1), "m", ROW["question"], ROW["db"])
    assert res["finished"] and res["sql"] and res["empty_replies"] == 1 and res["steps"] == 3, res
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
    curve = [{"threshold": 0.33, "automation_rate": 0.9, "wrong_rate": 0.01, "escalation_rate": 0.09},
             {"threshold": 0.67, "automation_rate": 0.9, "wrong_rate": 0.0, "escalation_rate": 0.1}]
    assert choose(curve, 0.01)["threshold"] == 0.67
    print("decide: unfinished runs escalate; choose(): ties go to fewer wrong answers")


async def test_weave_paths():
    """The Weave guardrail pattern (op.call + apply_scorer) and SqlAgent.predict, without weave.init."""
    orig = A.make_client
    try:
        patch_clients({"http://x": WRONG_SQL})
        res, call = await A.guarded_answer(ROW["question"], ROW["db"], model_name="m", base_url="http://x", n=3)
        print("guarded_answer:", res["guard_verdict"], "escalated", res["escalated"], type(call).__name__)
        assert res["escalated"] and res["escalation_reason"] == "calendar_guard"
        patch_clients({"http://x": ROW["gold_sql"]})
        out = await A.SqlAgent(model_name="m", base_url="http://x").predict(question=ROW["question"], db=ROW["db"])
        print("SqlAgent.predict(gold):", out["guard_verdict"], "escalated", out["escalated"])
        assert out["guard_verdict"] == "ok" and not out["escalated"]
    finally:
        A.make_client = orig


def test_recover_tool_calls():
    """Tool calls written as text are recovered only when they name one of our tools."""
    rec = A.recover_tool_calls
    garbled = rec('xon {"name": "get_schema", "arguments": {"table": "製品"}} </tool_call>', 2)
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in garbled] == \
        [("get_schema", {"table": "製品"})]
    as_string = rec('<tool_call>{"name": "run_sql", "arguments": "{\\"sql\\": \\"SELECT 1\\"}"}</tool_call>', 3)
    assert json.loads(as_string[0]["function"]["arguments"]) == {"sql": "SELECT 1"}
    assert len(rec('{"name": "get_schema", "arguments": {"table": "a"}} {"name": "get_schema", "arguments": {}}', 1)) == 2
    for text in ('結果は 1234 です。\n```sql\nSELECT 1 WHERE x = \'{a}\'\n```', '{"name": "drop_table", "arguments": {}}',
                 '回答: {"total": 5}', ""):
        assert rec(text, 1) == [], text
    print("recover_tool_calls: garbled and string-encoded calls recovered; answers and unknown tools ignored")


def test_prices():
    prices = load_prices()
    assert not any(k.startswith("_") for k in prices), "metadata keys must not be read as models"
    assert price_for("Qwen/Qwen3.6-35B-A3B", prices) == [0.10, 0.89]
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
    assert A.provider_for("http://localhost:8002/v1") == "vllm"
    assert A.provider_for("http://localhost:11434/v1") == "ollama"
    print("span_messages: user/assistant tool calls/tool results in GenAI form; providers by endpoint")


async def main():
    test_guard_no_false_alarms()
    test_guard_bounds()
    test_recover_tool_calls()
    test_prices()
    test_span_messages_and_provider()
    await test_confident_but_wrong()
    await test_cascade()
    await test_agreement()
    test_agreement_records()
    await test_voting_robustness()
    await test_empty_reply_retry()
    test_unfinished_and_ties()
    await test_weave_paths()
    print("ALL OFFLINE TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
