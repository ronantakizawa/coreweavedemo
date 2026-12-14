"""Signals and a Weave monitor on the assistant's production traffic, judged by LLMs on W&B Inference.

What runs where:
- The console (make demo) and simulate_traffic.py trace every question as one agent turn (the Agents view) and tag
  every call with the Weave attribute traffic=production. Evaluation runs do neither, so nothing here re-scores them.
- Signals (Agents view -> Signals): LLM judges Weave runs on every completed turn of the agent ja-sql-analyst
  (Monitors on op weave.genai.turn_ended, filtered to that agent):
  - likely-wrong (tag; quality): the evaluations' definition (wrong period, filter or grouping) and the agent's
    business-calendar glossary, applied to the SQL the reply shows. A turn judge sees the question and the reply but
    not the result rows, so the numbers are checked by the Traces-side monitor below. A reply that hands the question
    to an analyst is not tagged: escalations have their own signal.
  - escalated (tag; the business error rate): the reply hands the question to an analyst. The agent records the
    truth on the turn (attribute ja_sql.escalated), so signals_check.py measures how often the judge agrees.
  - response-quality (rating, 0-1): a generic judge with no domain rules, like Weave's Response Quality preset, kept
    to compare with likely-wrong.
  A turn judge's prompt must use the turn's variables ({input_messages}, {output_messages}, ...) and answer
  {"scores": [...]}. The Dec 12, 2026 attempt used a call's variables ({question}, {output}) and failed without a
  trace (zero scorer calls). Each signal is filtered to agent ja-sql-analyst: the judges' own model calls are root
  spans of another agent (Weave Chat Playground), and would otherwise be scored too.
- Monitor "monitor-likely-wrong" (quality, Traces side): after each production draft_answer call, the same judge
  definition scores the draft. The verdict is stored on the call as feedback (wandb.runnable.likely-wrong), next to
  the 年度 guardrail's (wandb.runnable.CalendarGuardrail). This is the judge the calibration below measured.
- No judge where none is needed: failed turns and turn latency come from the turn spans, empty-reply retries from the
  agent's own counters (signals_check.py), and the W&B Automations gate the evaluation runs (setup_alerts.py).

Thresholds. Signals have no threshold setting, so these are the operating rules; signals_check.py checks them:
- likely-wrong: any flag on an answered question opens its trace for review; 2 or more in a day means something
  changed (new question types, a model or provider change, a data change). The judge raised 0 false alarms on 329
  correct answers (below 1% at 95% confidence), so a flag is rarely noise; it caught 4 of 22 wrong answers, so it is
  a net under the vote and the guardrail, not a replacement.
- escalated: the day's escalated share above the test baseline + 2 standard errors, the Automations' method (deployed
  configuration: 1.1% on the factory test, gate 3% at 117 questions). Each 1% escalated costs about ¥30,000 a month in
  analyst time (business_assumptions.json).
- Response Quality: no threshold until it separates correct from wrong answers, which signals_check.py measures.
- Failed turns: any (0 API errors in 32 evaluation runs). p95 turn latency: above 25 s (evaluation p95 10.5-16.7 s).

The judge is DeepSeek-V4.1-Flash on W&B Inference, asked for JSON (about $0.0005 a verdict). --calibrate runs the
judge on the drafts Weave stored for three factory evaluations (351 answers whose correctness is known) and reports
what it catches and how often it cries wolf. Calibration on Dec 12, 2026 (results/monitor_calibration_*):
- gpt-oss-120b as the judge was unusable: even with the glossary and the full drafts it flagged 27% of the fine-tuned
  27B's correct answers (it misreads fiscal quarters), and 52 of its 351 verdicts came back garbled or empty.
- DeepSeek-V4.1-Flash (and Qwen3.8-27B, at ~10x the cost): 0 false alarms on 329 correct answers, but it catches few
  wrong ones: 4 of 22, and 1 of the 5 wrong answers that went out automatically (the vote and the guardrail had
  already escalated the rest).
Hence the likely-wrong threshold above. First production check of the monitor (32 simulated questions, Dec 12): one
flag, on a planted unanswerable question (the answer "0" came from counting rows, not summing defects).

Usage:
  python scripts/setup_monitors.py --calibrate     # judge 351 labelled factory drafts; the monitor isn't touched
  python scripts/setup_monitors.py                 # create (or update) the monitor and the 3 signals, and activate them
  python scripts/setup_monitors.py --deactivate    # stop them (they keep their history)
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from _common import RESULTS, WEAVE_PROJECT, read_jsonl, require_entity

import weave  # noqa: E402
from weave.flow.llm_structured_model import LLMStructuredCompletionModel  # noqa: E402
from weave.scorers import LLMAsAJudgeScorer  # noqa: E402
from weave.trace.builtin_object_classes.query import Query  # noqa: E402

from ja_sql.agent import GLOSSARY  # noqa: E402
from ja_sql.scorers import JUDGE_DEFINITION  # noqa: E402

# W&B Inference as Weave's server-side completions name it: the "coreweave/" provider, then the catalogue's model ID.
# DeepSeek-V4.1-Flash won the calibration (see the module docstring); --judge-model compares others.
JUDGE_MODEL = "coreweave/deepseek-ai/DeepSeek-V4.1-Flash"
# Only production calls: the console and simulate_traffic.py set this attribute; evaluations never do
PRODUCTION = Query(**{"$expr": {"$eq": [{"$getField": "attributes.traffic"}, {"$literal": "production"}]}})
# The judge gets the agent's own business-calendar rules: without them it reads 「2024年度」 as calendar 2024 and flags
# correct April-March queries (first calibration: 32-44% of correct answers flagged). {question} and {output} are
# filled per call; braces are doubled where the judge must see a literal JSON example.
LIKELY_WRONG_PROMPT = (JUDGE_DEFINITION + "\n\nThe company's business-calendar rules, which the assistant follows:"
                       + GLOSSARY + "\n\nQuestion: {question}\n"
                       "The assistant's draft: its tool calls with their results, the final SQL, the result rows and "
                       "its answer:\n{output}\n\n"
                       "A final query may compute a rate from numbers the assistant read in earlier tool calls: check "
                       "those numbers against the tool results, not against the final query alone.\n"
                       'Reply with JSON only: {{"likely_wrong": true or false, "reason": "one short sentence"}}')
# The labelled answers --calibrate judges: the factory test's first run of each model (117 questions each)
CALIBRATION_RUNS = ["gpt-oss-120b-glossary-n3_t0", "sft-qwen38-27b-glossary-n3_t0", "qwen3.8-27b-glossary-n3_t0"]

# The Signals: LLM judges Weave runs on every completed agent turn, listed in the Agents view's Signals tab. A turn
# judge's prompt reads the turn's own variables ({agent_name}, {input_messages}, {output_messages}, ...) and answers
# {"scores": [...]}: a tag with a confidence and a reason, or a rating. Braces are doubled where the judge must see a
# literal JSON example, because Weave fills the variables in with str.format.
AGENT = "ja-sql-analyst"
SIGNAL_OP = "weave.genai.turn_ended"  # a completed agent turn
# this agent's turns only: the judges' own model calls are root spans of another agent (Weave Chat Playground)
AGENT_TURNS = Query(**{"$expr": {"$eq": [{"$getField": "agent_name"}, {"$literal": AGENT}]}})
TURN = ("You review one completed turn of {agent_name}, a Japanese analytics assistant. The user asked a business "
        "question; the assistant queried a factory database with SQL and replied, showing the SQL it ran. You see the "
        "question and the reply, not the database or the result rows.\n\nQuestion:\n{input_messages}\n\n"
        "Reply:\n{output_messages}\n\n")


def tag_format(tag: str) -> str:
    """A tag judge's answer: the tag with a confidence and a reason when it applies, otherwise no scores."""
    return ('Reply with JSON only, no Markdown and no other text. If the tag applies: {{"scores": [{{"value": "' + tag
            + '", "confidence": <0.0 to 1.0>, "reason": "<one short sentence, grounded in the question or the '
            'reply>"}}]}}. If it does not apply: {{"scores": []}}.')


SIGNALS = {
    # quality: the evaluations' definition and the agent's calendar glossary, applied to the SQL the reply shows
    "likely-wrong": TURN + (
        "Tag the turn 'likely-wrong' if the SQL in the reply clearly does not match the question: wrong period (for "
        "example a calendar year when the question says 年度, 上期, 下期 or 四半期), wrong filter or wrong grouping, "
        "or if the reply does not answer what was asked. A reply that gives no answer and says the assistant will "
        "check with a person (担当者に確認します) is an escalation: don't tag it.\n\nThe company's business-calendar "
        "rules, which the assistant follows:" + GLOSSARY + "\n\n") + tag_format("likely-wrong"),
    # the business error rate: a question handed to an analyst (each 1% costs about ¥30,000 a month)
    "escalated": TURN + (
        "Tag the turn 'escalated' if the reply does not answer the question and instead says the assistant will "
        "check with a person (担当者に確認します), for example because its answers disagreed or the period it "
        "queried may not match the question.\n\n") + tag_format("escalated"),
    # generic quality with no domain rules, like Weave's Response Quality preset: kept to compare with likely-wrong
    "response-quality": TURN + (
        "Rate how well the reply answers the question: 1.0 answers exactly what was asked, clearly; 0.0 is wrong, "
        "off-topic, evasive or gives no answer. Judge only from the question and the reply.\n\n"
        'Reply with JSON only, no Markdown and no other text: {{"scores": [{{"value": <a rating from 0.0 to 1.0>, '
        '"confidence": <0.0 to 1.0>, "reason": "<one short sentence>"}}]}}.'),
}


def judge() -> LLMStructuredCompletionModel:
    """The judge model: JSON output, temperature 0, and room for a reasoning model's thinking before the JSON."""
    return LLMStructuredCompletionModel(name="ja-sql-judge", llm_model_id=JUDGE_MODEL,
                                        default_params={"response_format": "json_object", "temperature": 0.0,
                                                        "max_tokens": 8192})


def likely_wrong_scorer() -> LLMAsAJudgeScorer:
    return LLMAsAJudgeScorer(name="likely-wrong", model=judge(), scoring_prompt=LIKELY_WRONG_PROMPT)


def monitors() -> list[weave.Monitor]:
    """The Traces-side monitor, then the 3 signals. The monitor's name differs from its scorer's: a Weave project
    keeps one type per object name, and the scorer (likely-wrong) also exists on its own, from calibration."""
    return [weave.Monitor(name="monitor-likely-wrong", sampling_rate=1.0, scorers=[likely_wrong_scorer()],
                          op_names=["draft_answer"], query=PRODUCTION,
                          description="Quality: an LLM judge (DeepSeek-V4.1-Flash on W&B Inference, with the agent's "
                                      "calendar glossary) flags production answers whose SQL doesn't match the "
                                      "question or whose numbers the result doesn't support. Same definition as the "
                                      "evaluations' judge; calibrated at 0 false alarms on 329 correct answers.")] + [
        # a signal's scorer is named apart from its monitor: a Weave project keeps one type per object name
        weave.Monitor(name=f"signal-{tag}", sampling_rate=1.0, op_names=[SIGNAL_OP], query=AGENT_TURNS,
                      scorers=[LLMAsAJudgeScorer(name=f"turn-{tag}", model=judge(), scoring_prompt=prompt)],
                      description=f"Signal {tag}: an LLM judge (DeepSeek-V4.1-Flash on W&B Inference) on every "
                                  f"completed {AGENT} turn. Definition and thresholds: scripts/setup_monitors.py.")
        for tag, prompt in SIGNALS.items()]


def evaluation_drafts(client, run: str) -> list[tuple[str, dict]]:
    """(question, draft) for every question of a logged factory evaluation: the draft_answer calls Weave stored in the
    evaluation's trace, the same input the production monitor judges. The newest evaluation of that name is used
    (re-runs share names)."""
    name = run.replace("_t", "-t")  # results file name -> evaluation name, e.g. ...-n3_t0 -> ...-n3-t0
    roots = client.get_calls(filter={"trace_roots_only": True}, limit=600,
                             sort_by=[{"field": "started_at", "direction": "desc"}],
                             query={"$expr": {"$contains": {"input": {"$getField": "op_name"},
                                                            "substr": {"$literal": "Evaluation.evaluate"}}}})
    root = next(c for c in roots if c.display_name == name)
    calls = client.get_calls(filter={"trace_ids": [root.trace_id]}, limit=2000,
                             query={"$expr": {"$contains": {"input": {"$getField": "op_name"},
                                                            "substr": {"$literal": "/op/draft_answer:"}}}})
    return [(c.inputs["question"], json.loads(json.dumps(c.output, ensure_ascii=False, default=str))) for c in calls]


def calibrate() -> None:
    """Judge the factory test's answers, whose correctness is known, exactly as the likely-wrong monitor would."""
    scorer, client = likely_wrong_scorer(), weave.get_client()

    def one(item: tuple[str, dict, bool]) -> dict:
        question, draft, correct = item
        flagged, verdict = None, None
        for _ in range(3):  # a failed or malformed verdict is asked again; after 3 tries it stays unknown, never "ok"
            try:
                verdict = scorer.score(output=json.dumps(draft, ensure_ascii=False), question=question)
            except Exception as e:  # noqa: BLE001
                verdict = {"error": repr(e)[:200]}
            flagged = verdict.get("likely_wrong") if isinstance(verdict, dict) else None
            if isinstance(flagged, bool):
                break
        return {"question": question, "correct": correct, "flagged": flagged if isinstance(flagged, bool) else None,
                "reason": verdict.get("reason") if isinstance(verdict, dict) else None,
                "error": verdict.get("error") if isinstance(verdict, dict) else None}

    report = {}
    for name in CALIBRATION_RUNS:
        correct = {r["question"]: r["correct"] for r in read_jsonl(RESULTS / f"{name}.jsonl")}
        items = [(q, d, correct[q]) for q, d in evaluation_drafts(client, name) if q in correct]
        with ThreadPoolExecutor(max_workers=6) as ex:
            out = list(ex.map(one, items))
        judged = [o for o in out if o["flagged"] is not None]
        wrong, right = [o for o in judged if not o["correct"]], [o for o in judged if o["correct"]]
        tp = sum(o["flagged"] for o in wrong)
        flags = sum(o["flagged"] for o in judged)
        report[name] = {"answers": len(out), "unjudged": len(out) - len(judged), "wrong": len(wrong),
                        "flagged": flags, "caught": tp, "false_alarms": flags - tp,
                        "precision": tp / flags if flags else None, "recall": tp / len(wrong) if wrong else None,
                        "false_alarm_rate": (flags - tp) / len(right) if right else None, "verdicts": out}
        r = report[name]
        print(f"{name}: {r['answers']} answers ({r['unjudged']} unjudged), {r['wrong']} wrong; flagged {r['flagged']}: "
              f"caught {r['caught']}, false alarms {r['false_alarms']} ({100 * (r['false_alarm_rate'] or 0):.1f}% of "
              f"correct answers)", flush=True)
    out_file = RESULTS / f"monitor_calibration_{JUDGE_MODEL.split('/')[-1]}.json"
    out_file.write_text(json.dumps({"judge": JUDGE_MODEL, "runs": report}, ensure_ascii=False, indent=1))
    print("wrote", out_file)


def main() -> None:
    global JUDGE_MODEL  # --judge-model replaces the default for judge(), so calibration can compare judges
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="judge labelled factory answers; don't touch the monitors")
    ap.add_argument("--deactivate", action="store_true", help="stop the monitor and the signals")
    ap.add_argument("--judge-model", default=JUDGE_MODEL, help="the judge, as coreweave/<W&B Inference model ID>")
    args = ap.parse_args()
    JUDGE_MODEL = args.judge_model
    require_entity()
    weave.init(WEAVE_PROJECT)
    if args.calibrate:
        calibrate()
        return
    for m in monitors():
        if args.deactivate:
            weave.ref(f"{m.name}:latest").get().deactivate()
            print("deactivated", m.name)
        else:
            print("active:", m.name, m.activate().uri())


if __name__ == "__main__":
    main()
