"""Evaluate one or more agent configurations on the held-out factory set, in business terms.

Each question is answered with n samples (--vote, default 3). Their agreement is the confidence
signal: the agent answers automatically when confident and escalates to an analyst otherwise.
Besides accuracy, every run reports the safe automation rate, the wrong-answer rate and the
escalation rate at the confidence threshold that keeps wrong answers under the customer's limit,
plus cost per question and the monthly value (business_assumptions.json).

Writes three things for each configuration and trial:
  - a Weave evaluation (EvaluationLogger), for the per-question view and side-by-side comparisons,
  - a W&B run (job_type "eval") with summary metrics, a per-question table and the eval dataset
    artifact as input, so lineage shows which data version produced the numbers,
  - results/<name>_t<trial>.jsonl, the per-question record that compare.py uses for paired tests.

Rules carried over from earlier labs:
  - Same questions, tools, max_steps and scorer for every configuration; change one variable per run.
  - Smoke-test first (--limit 5) so a format or API problem doesn't waste a full run.
  - Repeat (--trials) and report the interval, not one number.

Usage:
  python scripts/run_eval.py --models deepseek-v4.1-flash --limit 5           # smoke test
  python scripts/run_eval.py --models deepseek-v4.1-flash,glm-5.3,closed --glossary
  python scripts/run_eval.py --models deepseek-v4.1-flash --glossary --trials 3   # large model + prompt fix
  python scripts/run_eval.py --models qwen3.6-35b-a3b --glossary               # cheap student, prompt fix only
  TRAINED_MODEL=wandb-artifact:///team/ja-text2sql/ja-sql-s1:step<N> python scripts/run_eval.py --models trained

The 年度 guardrail (--guard, default "mismatch") only changes the escalation decision, not the samples, so
each run also logs the business measures with the guard off (biz_noguard/*) and what the guard did
(guard/*: wrong answers prevented, false alarms, misses). cascade_report.py replays student -> large model
-> analyst from two of these runs.
"""
import argparse
import asyncio
import json
import os
from collections import defaultdict

import wandb
import weave
from weave import EvaluationLogger

from _common import DATA, ENTITY, PROJECT, RESULTS, ROOT, WEAVE_PROJECT, read_jsonl, require_entity, write_jsonl
from ja_sql.agent import SqlAgent, make_client
from ja_sql.business import guard_effect, load_assumptions, summarize
from ja_sql.calendar_guard import GUARD_MODES
from ja_sql.models import presets
from ja_sql.scorers import answer_grounded, efficiency, execution_accuracy, judge_likely_wrong
from ja_sql.stats import wilson

PRICES = json.loads(os.environ.get("PRICES_JSON", "{}"))  # {"model_id": [usd_per_M_input, usd_per_M_output]}


async def predict_all(agent: SqlAgent, rows: list[dict], concurrency: int) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    async def one(r):
        async with sem:
            try:
                return await agent.predict(question=r["question"], db=r["db"])
            except Exception as e:  # noqa: BLE001 - record API failures as failures, don't crash the run
                return {"answer": "", "sql": None, "rows": None, "finished": False, "error": repr(e)[:300]}
    return await asyncio.gather(*(one(r) for r in rows))


async def _judge_all(outs, rows, client, model):
    sem = asyncio.Semaphore(8)

    async def one(o, r):
        async with sem:
            try:
                return await judge_likely_wrong(o, r["question"], judge_client=client, judge_model=model)
            except Exception:  # noqa: BLE001
                return {"flagged": None}
    return await asyncio.gather(*(one(o, r) for o, r in zip(outs, rows)))


def cost_usd(model_id: str, out: dict) -> float | None:
    """Price every model that ran for this question (one model, or several in a cascade).

    Returns None when any of them has no price, so cost comparisons never silently undercount.
    """
    usage = out.get("usage_by_model") or {model_id: [out.get("input_tokens", 0), out.get("output_tokens", 0)]}
    total = 0.0
    for m, (i, o) in usage.items():
        p = PRICES.get(m)
        if not p:
            return None
        total += (i * p[0] + o * p[1]) / 1e6
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--glossary", action="store_true")
    ap.add_argument("--vote", type=int, default=3, help="samples per question (confidence signal)")
    ap.add_argument("--threshold", type=float, default=1.0, help="escalation threshold used live")
    ap.add_argument("--guard", choices=GUARD_MODES, default="mismatch", help="年度 guardrail mode")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--split", default="factory_eval")
    ap.add_argument("--judge", help="preset used as the LLM judge, e.g. gpt-oss-120b; measures Signal agreement")
    args = ap.parse_args()

    require_entity()
    weave.init(WEAVE_PROJECT)
    rows = read_jsonl(DATA / f"{args.split}.jsonl", args.limit)
    ps = presets()
    for key in args.models.split(","):
        cfg = ps[key]
        agent = SqlAgent(project=WEAVE_PROJECT if "wandb.ai" in cfg["base_url"] else None,
                         glossary=args.glossary, vote_n=args.vote, escalate_threshold=args.threshold,
                         guard=args.guard, **cfg)
        name = f"{key}{'-glossary' if args.glossary else ''}-n{args.vote}"
        assumptions = load_assumptions(ROOT / "business_assumptions.json")
        if not PRICES.get(cfg["model_name"]):
            print(f"WARNING: no price for {cfg['model_name']} in PRICES_JSON; cost and savings will be incomplete")
        for t in range(args.trials):
            outs = asyncio.run(predict_all(agent, rows, args.concurrency))
            ev = EvaluationLogger(name=f"{name}-t{t}", model=agent, dataset=rows,
                                  eval_attributes={"split": args.split, "trial": t, "limit": args.limit or 0})
            records, by_cat = [], defaultdict(list)
            judge_flags = [None] * len(rows)
            if args.judge:
                jc = ps[args.judge]
                jclient = make_client(jc["base_url"], jc.get("api_key_env", "WANDB_API_KEY"))
                judge_flags = [j["flagged"] for j in asyncio.run(_judge_all(outs, rows, jclient, jc["model_name"]))]
            for r, out, flag in zip(rows, outs, judge_flags):
                acc = execution_accuracy(out, r["gold_sql"], r["ordered"], r["db"], r["category"])
                grd = answer_grounded(out)
                eff = efficiency(out)
                pred = ev.log_prediction(inputs={"question": r["question"], "db": r["db"]}, output=out,
                                         example_id=r["id"], trial_index=t)
                pred.log_score("execution_accuracy", acc)
                pred.log_score("answer_grounded", grd)
                pred.log_score("efficiency", eff)
                pred.log_score("calendar_guard", {"verdict": out.get("guard_verdict", "n/a"),
                                                  "blocked": bool(out.get("guard_blocked"))})
                if flag is not None:
                    pred.log_score("judge_likely_wrong", {"flagged": flag})
                pred.finish()
                c = cost_usd(cfg["model_name"], out)
                records.append({"id": r["id"], "category": r["category"], "question": r["question"],
                                "correct": acc["correct"], "failure_type": acc["failure_type"],
                                "grounded": grd["grounded"], "sql": out.get("sql"), "cost_usd": c,
                                "api_error": bool(out.get("error")), "judge_flagged": flag,
                                "confidence": out.get("confidence", 0.0), "escalated": out.get("escalated", True),
                                "guard_verdict": out.get("guard_verdict", "n/a"),
                                "escalation_reason": out.get("escalation_reason"),
                                **{k: out.get(k, 0) for k in ("steps", "tool_calls", "tool_errors", "truncated",
                                                              "input_tokens", "output_tokens", "latency_s")}})
                by_cat[r["category"]].append(acc["correct"])
            k = sum(x["correct"] for x in records)
            n = len(records)
            lo, hi = wilson(k, n)
            costs = [x["cost_usd"] for x in records if x["cost_usd"] is not None]
            lat = sorted(x["latency_s"] for x in records)
            summary = {
                "accuracy": k / n, "accuracy_ci_low": lo, "accuracy_ci_high": hi, "n": n,
                "grounded_rate": sum(x["grounded"] for x in records) / n,
                "truncated_turns": sum(x["truncated"] for x in records),
                # API failures are reported separately so a rate limit isn't read as a model weakness
                "api_errors": sum(x["api_error"] for x in records),
                "latency_p50_s": lat[n // 2], "latency_p95_s": lat[min(n - 1, int(0.95 * n))],
                # Categories have different sizes (quarter questions are about a third), so also report
                # the macro average: every category weighted equally.
                "accuracy_macro": sum(sum(v) / len(v) for v in by_cat.values()) / len(by_cat),
                **{f"acc/{c}": sum(v) / len(v) for c, v in by_cat.items()},
            }
            judged = [x for x in records if x["judge_flagged"] is not None]
            if judged:  # how well the LLM-judge Signal tracks ground truth (wrong = not correct)
                tp = sum(x["judge_flagged"] and not x["correct"] for x in judged)
                fp = sum(x["judge_flagged"] and x["correct"] for x in judged)
                fn = sum(not x["judge_flagged"] and not x["correct"] for x in judged)
                summary["judge_precision"] = tp / (tp + fp) if tp + fp else 0.0
                summary["judge_recall"] = tp / (tp + fn) if tp + fn else 0.0
            if costs and k:
                summary["usd_per_correct"] = sum(costs) / k
            biz = summarize(records, assumptions, guard=args.guard)
            summary |= {f"biz/{k2}": v for k2, v in biz["chosen"].items() if v is not None}
            summary |= {f"biz/{k2}": v for k2, v in biz["value"].items() if v is not None}
            if biz["usd_per_question"] is not None:
                summary["biz/usd_per_question"] = biz["usd_per_question"]
            # Same samples, guard off: the confidence-only policy, for the "what did the guard add" view
            nog = summarize(records, assumptions, guard="off")
            summary |= {f"biz_noguard/{k2}": v for k2, v in (nog["chosen"] | nog["value"]).items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)}
            ge = guard_effect(records, threshold=biz["chosen"]["threshold"] or args.threshold, guard=args.guard)
            summary |= {f"guard/{k2}": v for k2, v in ge.items() if v is not None}
            summary["guard/unverifiable"] = sum(x["guard_verdict"] == "unverifiable" for x in records)
            ev.log_summary(summary)
            write_jsonl(RESULTS / f"{name}_t{t}.jsonl", records)

            run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="eval", name=f"eval-{name}-t{t}",
                             config={"model": cfg["model_name"], "preset": key, "glossary": args.glossary,
                                     "vote_n": args.vote, "escalate_threshold": args.threshold, "guard": args.guard, "max_steps": agent.max_steps, "split": args.split,
                                     "trial": t, "limit": args.limit or 0}, reinit=True)
            run.use_artifact("factory-eval:latest")
            table = wandb.Table(columns=list(records[0].keys()), data=[list(x.values()) for x in records])
            curve = wandb.Table(columns=list(biz["curve"][0].keys()), data=[list(p.values()) for p in biz["curve"]])
            run.log({"per_question": table, "policy_curve": curve,
                     "automation_vs_wrong": wandb.plot.line(curve, "wrong_rate", "automation_rate",
                                                            title="Safe automation vs wrong answers"),
                     **summary})
            res = wandb.Artifact(f"eval-results-{name}", type="eval-results", metadata=summary)
            res.add_file(str(RESULTS / f"{name}_t{t}.jsonl"))
            run.log_artifact(res)
            run.finish()
            c = biz["chosen"]
            print(f"{name} t{t}: accuracy {k}/{n} = {k / n:.3f} (95% CI {lo:.3f}-{hi:.3f}) | "
                  f"automation {c['automation_rate']:.2f}, wrong {c['wrong_rate']:.3f}, "
                  f"escalated {c['escalation_rate']:.2f} at threshold {c['threshold']} | "
                  f"monthly saving ¥{biz['value']['monthly_saving_yen']:,}")


if __name__ == "__main__":
    main()
