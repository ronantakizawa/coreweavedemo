"""Offline checks for the 年度 guardrail and the cascade (no API key needed). Run: python tests/test_guard_cascade.py"""
import os, sys; os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import asyncio, json, sys
import asyncio, json, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from openai.types.chat import ChatCompletion
from ja_sql.agent import run_episode, run_voted
from ja_sql.scorers import execution_accuracy, answer_grounded, efficiency, failure_type
from ja_sql.stats import mcnemar_exact, wilson
rows=[json.loads(l) for l in open("data/factory_eval.jsonl")]
row=next(r for r in rows if r["category"]=="fiscal_year")
wrong_sql=row["gold_sql"].replace("-04-01","-01-01").replace("-03-31","-12-31")
class Fake:
    def __init__(self, sql): self.sql=sql; self.chat=self; self.completions=self; self.n=0
    async def create(self, **kw):
        self.n+=1
        if self.n==1:
            msg={"role":"assistant","content":None,"tool_calls":[{"id":"c1","type":"function","function":{"name":"list_tables","arguments":"{}"}}]}; fr="tool_calls"
        elif self.n==2:
            msg={"role":"assistant","content":None,"tool_calls":[{"id":"c2","type":"function","function":{"name":"run_sql","arguments":json.dumps({"sql":self.sql},ensure_ascii=False)}}]}; fr="tool_calls"
        else:
            last=[m for m in kw["messages"] if m["role"]=="tool"][-1]["content"]
            v=json.loads(last)["rows"]
            msg={"role":"assistant","content":f"合計は {v[0][0]} です。\n```sql\n{self.sql}\n```"}; fr="stop"
        return ChatCompletion.model_validate({"id":"x","object":"chat.completion","created":0,"model":"fake",
            "choices":[{"index":0,"finish_reason":fr,"message":msg}],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}})

import ja_sql.agent as A
from ja_sql.agent import answer_with_policy, answer_cascade, guarded_answer
from ja_sql.scorers import execution_accuracy


def gold_has_no_false_alarms():
    from ja_sql.calendar_guard import calendar_check
    n = 0
    for f in ("factory_eval", "factory_traffic", "logistics_train", "logistics_val"):
        for line in open(f"data/{f}.jsonl"):
            r = json.loads(line)
            assert calendar_check(r["question"], r["gold_sql"])["verdict"] == "ok", r["question"]
            n += 1
    print(f"guardrail: 0 false alarms on {n} gold queries")


async def main():
    gold_has_no_false_alarms()
    # 1) shared misreading: all 3 samples agree on the calendar-year range -> confident but wrong
    # run_voted creates episodes with the same client; give it a fresh Fake per call via a wrapper
    class Wrap:
        def __init__(self, sql): self.sql=sql; self.chat=self; self.completions=self; self.fakes={}
        async def create(self, **kw):
            key=id(kw["messages"])  # one Fake per episode (messages list is per episode)
            f=self.fakes.setdefault(key, Fake(self.sql)); return await f.create(**kw)
    for mode in ("off","mismatch"):
        res = await answer_with_policy(Wrap(wrong_sql), "m", row["question"], row["db"], n=3, guard=mode)
        acc = execution_accuracy(res, row["gold_sql"], row["ordered"], row["db"])
        print(f"guard={mode}: conf={res['confidence']} verdict={res['guard_verdict']} escalated={res['escalated']} "
              f"reason={res['escalation_reason']} correct_if_answered={acc['correct']}")
        assert res["confidence"] == 1.0 and res["guard_verdict"] == "mismatch"
        assert res["escalated"] == (mode == "mismatch")
    # 2) cascade: student wrong-but-confident (blocked by guard) -> teacher right
    res = await answer_cascade([("student", Wrap(wrong_sql), "s"), ("teacher", Wrap(row["gold_sql"]), "t")],
                               row["question"], row["db"], n=3)
    print("cascade tier:", res["tier"], "usage:", res["usage_by_model"], "escalated:", res["escalated"])
    assert res["tier"] == "teacher" and set(res["usage_by_model"]) == {"s", "t"}
    res = await answer_cascade([("student", Wrap(wrong_sql), "s"), ("teacher", Wrap(wrong_sql), "t")],
                               row["question"], row["db"], n=3)
    print("cascade both wrong ->", res["tier"], res["answer"][:30]); assert res["tier"] == "analyst"
    # 3) Weave op path (.call + apply_scorer) without weave.init
    orig = A.make_client; A.make_client = lambda *a, **k: Wrap(wrong_sql)
    try:
        res, call = await guarded_answer(row["question"], row["db"], model_name="m", base_url="http://x", n=3)
    finally:
        A.make_client = orig
    print("guarded_answer:", res["guard_verdict"], res["escalated"], type(call).__name__)
    assert res["escalated"] and res["escalation_reason"] == "calendar_guard"
    # 4) SqlAgent.predict end to end
    A.make_client = lambda *a, **k: Wrap(row["gold_sql"])
    try:
        out = await A.SqlAgent(model_name="m", base_url="http://x").predict(question=row["question"], db=row["db"])
    finally:
        A.make_client = orig
    print("predict(gold):", out["guard_verdict"], out["escalated"])
    assert out["guard_verdict"] == "ok" and not out["escalated"]
    print("ALL GUARD TESTS PASSED")
asyncio.run(main())
