"""The Signals on live traffic, checked against the truth.

Each traffic question's signal verdicts (setup_monitors.py: likely-wrong, escalated, response-quality) go next to what
is known about it: whether the answer its samples agreed on is right (its gold SQL re-run with
ja_sql.scorers.execution_accuracy; a planted unanswerable question answered with numbers counts as wrong) and whether
the agent escalated it. Next to them, what needs no judge: failed turns, empty-reply retries, latency and the escalated
share, against the thresholds in setup_monitors.py. The Traces-side monitor's verdict on the same answer
(monitor-likely-wrong, which also sees the result rows) is shown for comparison.

Two answer policies: the one the traffic ran with (the log's threshold; simulate_traffic.py defaults to all 3 samples
agreeing) and the deployed one, a 2-of-3 majority, replayed on the same answers with the agent's own decide(). The
escalated share is gated against the factory test's at the same policy plus 2 standard errors (setup_alerts.py's
method), without the planted questions: they exist to be escalated, and are checked on their own.

Reads only: the traffic log, the turn spans (Weave's agent spans, joined by conversation_id) and the feedback the
signals and the monitor stored. Answers are scored before weave.init, so the scoring logs no calls.

Input: results/<--log> from simulate_traffic.py (which records each question's conversation_id).
Output: results/<--out> and a printed summary.

Usage: python scripts/signals_check.py [--log traffic_log_signals.jsonl] [--out signals_check.json]
"""
import argparse
import json
import math
import statistics
from datetime import timedelta

from _common import ROOT, RESULTS, WEAVE_PROJECT, read_jsonl, require_entity

import weave  # noqa: E402

from ja_sql.agent import decide  # noqa: E402
from ja_sql.business import load_assumptions, summarize  # noqa: E402
from ja_sql.scorers import execution_accuracy  # noqa: E402
from setup_monitors import AGENT, SIGNALS  # noqa: E402

# The deployed configuration: gpt-oss-120b + glossary + guardrail answers on a 2-of-3 majority (the threshold the
# factory test chose in 2 of its 3 runs); its 3 factory runs give the escalation baseline at any threshold.
DEPLOYED = 2 / 3
DEPLOYED_RUNS = [f"gpt-oss-120b-glossary-n3_t{t}" for t in range(3)]
P95_GATE_S, FLAGS_A_DAY = 25.0, 2  # setup_monitors.py's latency gate and likely-wrong flags a day


def test_escalation(threshold: float) -> float:
    """The deployed configuration's escalation rate on the factory test at this threshold, mean of its 3 runs."""
    a = load_assumptions(ROOT / "business_assumptions.json")
    rates = []
    for run in DEPLOYED_RUNS:
        curve = summarize(read_jsonl(RESULTS / f"{run}.jsonl"), a, guard="mismatch")["curve"]
        rates.append(min(curve, key=lambda p: abs(p["threshold"] - threshold))["escalation_rate"])
    return statistics.mean(rates)


def spans_for(client, conversations: set[str]) -> dict[str, dict]:
    """The invoke_agent span (the turn) of each conversation, keyed by conversation_id: one turn per question."""
    out, offset = {}, 0
    query = {"$expr": {"$in": [{"$getField": "conversation_id"}, [{"$literal": c} for c in sorted(conversations)]]}}
    while True:
        res = client.server.agent_spans_query({"project_id": client.project_id, "query": query, "limit": 500,
                                               "offset": offset})
        spans = res.model_dump()["spans"]
        for s in spans:
            if s["operation_name"] == "invoke_agent" and s["agent_name"] == AGENT:
                out[s["conversation_id"]] = s
        if len(spans) < 500:
            return out
        offset += 500


def feedback_since(client, since: str, feedback_type: str) -> list[dict]:
    """Every feedback row of one type created after since (ISO time, UTC), oldest first."""
    rows, offset = [], 0
    query = {"$expr": {"$and": [{"$gt": [{"$getField": "created_at"}, {"$literal": since}]},
                                {"$eq": [{"$getField": "feedback_type"}, {"$literal": feedback_type}]}]}}
    while True:
        res = client.server.feedback_query({"project_id": client.project_id, "query": query, "limit": 1000,
                                            "offset": offset, "sort_by": [{"field": "created_at", "direction": "asc"}]})
        batch = [r if isinstance(r, dict) else r.model_dump() for r in res.result]
        rows += batch
        if len(batch) < 1000:
            return rows
        offset += 1000


def monitor_verdicts(client, since: str) -> dict[str, list]:
    """The Traces-side monitor's likely-wrong verdicts on draft_answer calls since then: question -> [(the call's
    start, verdict)], so each turn takes the verdict on the call made during it."""
    fb = feedback_since(client, since, "wandb.runnable.likely-wrong")
    by_call = {r["weave_ref"].split("/call/")[-1]: (r["payload"].get("output") or {}).get("likely_wrong") for r in fb}
    out: dict[str, list] = {}
    if by_call:
        for c in client.server.calls_query_stream({"project_id": client.project_id, "filter": {"call_ids": list(by_call)},
                                                   "columns": ["id", "inputs", "started_at"]}):
            if isinstance(by_call.get(c.id), bool):
                out.setdefault(c.inputs["question"], []).append((c.started_at, by_call[c.id]))
    return out


def utc(t):
    """A span or call time as a naive UTC datetime (the APIs return datetimes, some with a time zone)."""
    return t.replace(tzinfo=None) if t.tzinfo else t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="traffic_log_signals.jsonl", help="traffic log under results/")
    ap.add_argument("--out", default="signals_check.json", help="output file under results/")
    args = ap.parse_args()
    log = read_jsonl(RESULTS / args.log)
    if not all(r.get("conversation_id") for r in log):
        raise SystemExit(f"{args.log} has no conversation ids: run simulate_traffic.py again")
    ran_at = log[0].get("threshold", 1.0)  # simulate_traffic.py's default before it logged its threshold

    # The truth, before weave.init: is the answer the samples agreed on right (escalated or not), and would the
    # deployed policy have escalated it?
    for r in log:
        r["planted"] = r.get("gold_sql") is None
        r["majority_correct"] = (None if not r.get("sql") else False if r["planted"] else
                                 bool(execution_accuracy(r, r["gold_sql"], r.get("ordered", False), r["db"],
                                                         r.get("category", ""))["correct"]))
        r["escalated_deployed"] = decide(r, r["question"], threshold=DEPLOYED, guard=r.get("guard_mode", "mismatch"),
                                         check={"verdict": r.get("guard_verdict")})["escalated"]
    baseline = {"as_run": test_escalation(ran_at), "deployed": test_escalation(DEPLOYED)}

    require_entity()
    client = weave.init(WEAVE_PROJECT)
    spans = spans_for(client, {r["conversation_id"] for r in log})
    missing = [r["id"] for r in log if r["conversation_id"] not in spans]
    if missing:
        raise SystemExit(f"no turn span for {missing}")
    since = min(utc(s["started_at"]) for s in spans.values()).strftime("%Y-%m-%dT%H:%M:%S")
    # each signal's verdict on each turn: the feedback names the turn's trace (span_trace_id) and, in trigger_ref,
    # the signal that scored it
    verdicts: dict[str, dict] = {}
    for f in feedback_since(client, since, "wandb.agent_monitor"):
        tag = f["trigger_ref"].split("/object/signal-")[-1].split(":")[0]
        v = verdicts.setdefault(f["span_trace_id"], {})
        v[tag] = f["scorer_ratings"].get("_rating_") if tag == "response-quality" else tag in (f["scorer_tags"] or [])
    monitor = monitor_verdicts(client, since)
    weave.finish()

    turns = []
    for r in log:
        s = spans[r["conversation_id"]]
        v = verdicts.get(s["trace_id"], {})
        start, end = utc(s["started_at"]), utc(s["ended_at"]) + timedelta(seconds=5)
        mon = [x for t, x in monitor.get(r["question"], []) if start <= utc(t) <= end]
        turns.append({"id": r["id"], "trace_id": s["trace_id"], "category": r.get("category"),
                      "planted": r["planted"], "confidence": r.get("confidence"), "escalated": bool(r.get("escalated")),
                      "escalated_deployed": r["escalated_deployed"], "majority_correct": r["majority_correct"],
                      "failed": s["status_code"] == "ERROR" or bool(r.get("error")),
                      "empty_replies": r.get("empty_replies", 0), "latency_s": r.get("latency_s"),
                      "likely_wrong": v.get("likely-wrong"), "escalated_tag": v.get("escalated"),
                      "quality": v.get("response-quality"), "monitor_likely_wrong": mon[-1] if mon else None,
                      "verdicts": len(set(SIGNALS) & set(v))})

    n = len(turns)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 3) if xs else None

    def policy(key: str, threshold: float, base: float) -> dict:
        """What one answer policy did: escalations (the planted questions apart), answers and wrong answers, and
        the escalation gate: the factory test's rate at this policy + 2 binomial standard errors."""
        real = [t for t in turns if not t["planted"]]
        share = sum(t[key] for t in real) / len(real)
        gate = base + 2 * math.sqrt(base * (1 - base) / len(real))
        answered = [t for t in turns if not t[key]]
        return {"threshold": round(threshold, 4), "escalated": sum(t[key] for t in turns),
                "planted_escalated": sum(t[key] for t in turns if t["planted"]),
                "real_escalated": sum(t[key] for t in real), "real": len(real), "share": round(share, 4),
                "test_rate": round(base, 4), "gate": round(gate, 4), "fires": share > gate,
                "answered": len(answered), "answered_wrong": sum(t["majority_correct"] is False for t in answered)}

    answered = [t for t in turns if not t["escalated"]]  # as run: the replies the judges saw
    flagged = [t for t in answered if t["likely_wrong"]]
    lat = sorted(t["latency_s"] for t in turns)
    p95 = lat[max(0, math.ceil(0.95 * n) - 1)]  # nearest rank
    summary = {
        "log": args.log, "turns": n, "planted": sum(t["planted"] for t in turns),
        "turns_with_all_verdicts": sum(t["verdicts"] == len(SIGNALS) for t in turns),
        "as_run": policy("escalated", ran_at, baseline["as_run"]),
        "deployed": policy("escalated_deployed", DEPLOYED, baseline["deployed"]),
        "majority_right_when_escalated": [sum(t["majority_correct"] is True for t in turns if t["escalated"]
                                              and not t["escalated_deployed"]),
                                          sum(t["escalated"] and not t["escalated_deployed"] for t in turns)],
        "likely_wrong": {"flagged": len(flagged), "caught": sum(t["majority_correct"] is False for t in flagged),
                         "false_alarms": sum(t["majority_correct"] is True for t in flagged),
                         "answered": len(answered), "flags_a_day": FLAGS_A_DAY, "fires": len(flagged) >= FLAGS_A_DAY},
        "monitor_likely_wrong": {"flagged": sum(bool(t["monitor_likely_wrong"]) for t in answered),
                                 "judged": sum(t["monitor_likely_wrong"] is not None for t in answered)},
        "escalated_tag": {"agree": sum(t["escalated_tag"] == t["escalated"] for t in turns),
                          "missed": sum(t["escalated"] and not t["escalated_tag"] for t in turns),
                          "false": sum(bool(t["escalated_tag"]) and not t["escalated"] for t in turns)},
        "quality_mean": {"answered_right": mean(t["quality"] for t in answered if t["majority_correct"]),
                         "answered_wrong": mean(t["quality"] for t in answered if t["majority_correct"] is False),
                         "escalated": mean(t["quality"] for t in turns if t["escalated"])},
        "failed_turns": sum(t["failed"] for t in turns),
        "empty_replies_per_turn": {"escalated": mean(t["empty_replies"] for t in turns if t["escalated"]),
                                   "answered": mean(t["empty_replies"] for t in answered)},
        "max_empty_replies": max(t["empty_replies"] for t in turns),
        "p95_latency_s": round(p95, 1), "p95_gate_s": P95_GATE_S, "latency_fires": p95 > P95_GATE_S,
        "turns_detail": turns,
    }
    (RESULTS / args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "turns_detail"}, ensure_ascii=False, indent=1))
    print("wrote", RESULTS / args.out)


if __name__ == "__main__":
    main()
