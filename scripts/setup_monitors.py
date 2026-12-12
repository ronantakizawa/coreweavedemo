"""Weave monitor (Signal) on the assistant's production traffic, judged by an LLM on W&B Inference.

What runs where:
- The console (make demo) and simulate_traffic.py tag every answer they produce with the Weave attribute
  traffic=production. Evaluation runs don't, so the monitor never re-scores the thousands of evaluation calls.
- Monitor "monitor-likely-wrong" (quality): after each production draft_answer call, Weave's server runs an LLM judge
  on W&B Inference with the definition the evaluations already use (ja_sql.scorers.JUDGE_DEFINITION) plus the agent's
  business-calendar glossary: does the SQL clearly not match the question (period, filter, grouping), or does the
  answer state a number the result doesn't support? The verdict is stored on the call as feedback
  (wandb.runnable.likely-wrong), next to the 年度 guardrail's (wandb.runnable.CalendarGuardrail).
- What needs no judge stays deterministic: the guardrail's verdict on every call, whether each turn was escalated
  (the turn attribute ja_sql.escalated; each 1% escalated costs about ¥30,000 a month), and the W&B Automations on
  evaluation runs (accuracy, escalations, guardrail blocks, latency, API errors). A judge-based escalation monitor on
  agent turns (op weave.genai.turn_ended) was tried on Dec 12, 2026 and produced no scores on Forge; it is deactivated.

The judge is DeepSeek-V4.1-Flash on W&B Inference, asked for JSON (about $0.0005 a verdict). --calibrate runs the
judge on the drafts Weave stored for three factory evaluations (351 answers whose correctness is known) and reports
what it catches and how often it cries wolf. Calibration on Dec 12, 2026 (results/monitor_calibration_*):
- gpt-oss-120b as the judge was unusable: even with the glossary and the full drafts it flagged 27% of the fine-tuned
  27B's correct answers (it misreads fiscal quarters), and 52 of its 351 verdicts came back garbled or empty.
- DeepSeek-V4.1-Flash (and Qwen3.8-27B, at ~10x the cost): 0 false alarms on 329 correct answers, but it catches few
  wrong ones: 4 of 22, and 1 of the 5 wrong answers that went out automatically (the vote and the guardrail had
  already escalated the rest).
So a flag is worth reading every time, and the monitor is a net under the vote and the guardrail, not a replacement.
Alert rule that follows: any likely-wrong flag on an answered question opens its trace for review; 2 or more in a day
(false-alarm rate measured at 0 of 329, below 1% at 95% confidence) means something changed: new question types,
a model or provider change, or a data change. First production check (32 simulated questions, Dec 12): one flag, on
a planted unanswerable question (the answer "0" came from counting rows, not summing defects).

Usage:
  python scripts/setup_monitors.py --calibrate     # judge 351 labelled factory drafts; the monitor isn't touched
  python scripts/setup_monitors.py                 # create (or update) the monitor and activate it
  python scripts/setup_monitors.py --deactivate    # stop it (it keeps its history)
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


def judge() -> LLMStructuredCompletionModel:
    """The judge model: JSON output, temperature 0, and room for a reasoning model's thinking before the JSON."""
    return LLMStructuredCompletionModel(name="ja-sql-judge", llm_model_id=JUDGE_MODEL,
                                        default_params={"response_format": "json_object", "temperature": 0.0,
                                                        "max_tokens": 8192})


def likely_wrong_scorer() -> LLMAsAJudgeScorer:
    return LLMAsAJudgeScorer(name="likely-wrong", model=judge(), scoring_prompt=LIKELY_WRONG_PROMPT)


def monitors() -> list[weave.Monitor]:
    """The monitor. Its name differs from its scorer's: a Weave project keeps one type per object name, and the
    scorer (likely-wrong) also exists on its own, from calibration."""
    return [weave.Monitor(name="monitor-likely-wrong", sampling_rate=1.0, scorers=[likely_wrong_scorer()],
                          op_names=["draft_answer"], query=PRODUCTION,
                          description="Quality: an LLM judge (DeepSeek-V4.1-Flash on W&B Inference, with the agent's "
                                      "calendar glossary) flags production answers whose SQL doesn't match the "
                                      "question or whose numbers the result doesn't support. Same definition as the "
                                      "evaluations' judge; calibrated at 0 false alarms on 329 correct answers.")]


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
    ap.add_argument("--deactivate", action="store_true", help="stop both monitors")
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
