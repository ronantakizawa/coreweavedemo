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
import random
from collections import defaultdict

import wandb
import weave
from weave import EvaluationLogger

from _common import (DATA, ENTITY, PROJECT, RESULTS, ROOT, WEAVE_PROJECT, git_rev, read_jsonl, require_entity,
                     write_jsonl)
from ja_sql.agent import SqlAgent, make_client, provider_for
from ja_sql.business import guard_effect, load_assumptions, summarize
from ja_sql.calendar_guard import GUARD_MODES
from ja_sql.models import load_prices, lora_artifact, presets, price_for
from ja_sql.scorers import answer_grounded, efficiency, execution_accuracy, judge_likely_wrong
from ja_sql.stats import wilson

PRICES = load_prices()  # {"model_id": [usd_per_M_input, usd_per_M_output]} from prices.json (+ PRICES_JSON)


async def run_trial(agent: SqlAgent, rows: list[dict], ev: EvaluationLogger, trial: int, concurrency: int,
                    judge: tuple[str, str, str] | None = None) -> list[tuple]:
    """Answer and score every question for one trial.

    Each question is logged as an evaluation row *before* the agent runs (`with ev.log_prediction(...)`),
    so the agent's trace (predict -> draft_answer -> chat / tool calls, plus the 年度 guardrail verdict)
    nests under that row: clicking a failed row in Weave Evaluations opens its tool calls and SQL.
    Scorers run inside their own score calls (`with pred.log_score(...)`), so they stay out of the
    agent's trace. API failures are recorded on the row, not raised, so a late error can't lose the run.
    """
    sem = asyncio.Semaphore(concurrency)
    # The judge client is created inside this event loop (one asyncio.run per trial).
    jclient = make_client(judge[0], judge[1], WEAVE_PROJECT) if judge else None

    async def one(r: dict) -> tuple:
        async with sem:
            with ev.log_prediction(inputs={"question": r["question"], "db": r["db"]},
                                   example_id=r["id"], trial_index=trial) as pred:
                try:
                    out = await agent.predict(question=r["question"], db=r["db"])
                except Exception as e:  # noqa: BLE001 - record API failures as failures, don't crash the run
                    out = {"answer": "", "sql": None, "rows": None, "finished": False, "escalated": True,
                           "error": repr(e)[:300]}
                pred.output = out
                with pred.log_score("execution_accuracy") as s:
                    try:  # in a thread (the gold and predicted queries can be slow on large databases)
                        acc = await asyncio.to_thread(execution_accuracy, out, r["gold_sql"], r["ordered"],
                                                      r["db"], r["category"])
                    except Exception as e:  # noqa: BLE001 - e.g. the gold query timed out under load
                        print(f"scorer error on {r['id']}: {e!r}"[:300])
                        acc = {"correct": False, "failure_type": "scorer_error"}
                    s.value = acc
                with pred.log_score("answer_grounded") as s:
                    s.value = grd = answer_grounded(out)
                with pred.log_score("efficiency") as s:
                    s.value = efficiency(out)
                with pred.log_score("calendar_guard") as s:
                    s.value = {"verdict": out.get("guard_verdict", "n/a"), "blocked": bool(out.get("guard_blocked"))}
                flag = None
                if judge:
                    with pred.log_score("judge_likely_wrong") as s:
                        try:
                            s.value = await judge_likely_wrong(out, r["question"], judge_client=jclient,
                                                               judge_model=judge[2])
                        except Exception:  # noqa: BLE001 - a judge failure is "no verdict", not a wrong answer
                            s.value = {"flagged": None}
                    flag = s.value["flagged"]
            return out, acc, grd, flag

    return await asyncio.gather(*(one(r) for r in rows))


# The dataset Artifact behind each test set (log_data.py, build_mix.py, make_measure_examples.py --log)
SPLIT_ARTIFACTS = {"factory_eval": "factory-eval:latest", "factory_traffic": "factory-traffic:latest",
                   "factory_probe": "factory-probe:latest", "manufacturing_ja": "text2sql-tests-ja:latest",
                   "spider_dev_ja": "text2sql-tests-ja:latest", "bird_dev_ja": "text2sql-tests-ja:latest",
                   "bird_dev_ja_flagged": "bird-dev-ja-flagged:latest"}  # build_flagged_dev.py --log


def stratified_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """n questions taken round-robin across categories (seeded), so a small smoke run covers every category."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    for group in by_cat.values():
        rng.shuffle(group)
    out, i = [], 0
    while len(out) < min(n, len(rows)):
        out += [g[i] for g in by_cat.values() if i < len(g)][: n - len(out)]
        i += 1
    return sorted(out, key=lambda r: r["id"])


def cost_usd(model_id: str, out: dict) -> float | None:
    """Price every model that ran for this question (one model, or several in a cascade).

    Returns None when any of them has no price, so cost comparisons never silently undercount.
    """
    usage = out.get("usage_by_model") or {model_id: [out.get("input_tokens", 0), out.get("output_tokens", 0)]}
    total = 0.0
    for m, (i, o) in usage.items():
        p = price_for(m, PRICES)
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
    ap.add_argument("--limit", type=int, help="first N questions (the file is grouped by category)")
    ap.add_argument("--sample", type=int, help="N questions sampled across categories (seeded, same set every run)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--split", default="factory_eval")
    ap.add_argument("--judge", help="preset used as the LLM judge, e.g. gpt-oss-120b; measures Signal agreement")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip a trial whose results file already has every question (resume a stopped pipeline)")
    args = ap.parse_args()

    require_entity()
    weave.init(WEAVE_PROJECT)
    rows = read_jsonl(DATA / f"{args.split}.jsonl", args.limit)
    if args.sample:  # a fixed subset across categories: every model sees the same questions (paired tests work)
        rows = stratified_sample(rows, args.sample)
    ps = presets()
    for key in args.models.split(","):
        cfg = ps[key]
        # W&B-served models (W&B Inference, and LoRAs served from Forge's training API) are billed to a project
        agent = SqlAgent(project=WEAVE_PROJECT if provider_for(cfg["base_url"]) == "wandb" else None,
                         glossary=args.glossary, vote_n=args.vote, escalate_threshold=args.threshold,
                         guard=args.guard, **cfg)
        # other test sets (build_mix.py: spider_dev_ja, bird_dev_ja, manufacturing_ja) carry their name, so they can't
        # overwrite the factory results, whose names stay as they were
        name = (f"{key}{'-glossary' if args.glossary else ''}-n{args.vote}"
                + ("" if args.split == "factory_eval" else f"-{args.split}"))
        assumptions = load_assumptions(ROOT / "business_assumptions.json")
        if not price_for(cfg["model_name"], PRICES):
            print(f"WARNING: no price for {cfg['model_name']} in prices.json; cost and savings will be incomplete")
        jc = ps[args.judge] if args.judge else None
        judge = (jc["base_url"], jc.get("api_key_env", "WANDB_API_KEY"), jc["model_name"]) if jc else None
        for t in range(args.trials):
            done = RESULTS / f"{name}_t{t}.jsonl"
            if args.skip_done and done.exists() and sum(1 for _ in done.open(encoding="utf-8")) == len(rows):
                print(f"skip {done.name}: already complete ({len(rows)} rows)")
                continue
            ev = EvaluationLogger(name=f"{name}-t{t}", model=agent, dataset=rows,
                                  eval_attributes={"split": args.split, "trial": t, "limit": args.limit or 0,
                                                   "sample": args.sample or 0,
                                                   "git": git_rev()})
            scored = asyncio.run(run_trial(agent, rows, ev, t, args.concurrency, judge))
            records, by_cat = [], defaultdict(list)
            for r, (out, acc, grd, flag) in zip(rows, scored):
                c = cost_usd(cfg["model_name"], out)
                records.append({"id": r["id"], "category": r["category"], "question": r["question"],
                                "correct": acc["correct"], "failure_type": acc["failure_type"],
                                "grounded": grd["grounded"], "sql": out.get("sql"), "cost_usd": c,
                                "api_error": bool(out.get("error")), "judge_flagged": flag,
                                "confidence": out.get("confidence", 0.0), "escalated": out.get("escalated", True),
                                "finished": bool(out.get("finished", False)),
                                "guard_verdict": out.get("guard_verdict", "n/a"),
                                "escalation_reason": out.get("escalation_reason"),
                                **{k: out.get(k, 0) for k in ("steps", "tool_calls", "tool_errors", "truncated",
                                                              "recovered_tool_calls", "empty_replies",
                                                              "input_tokens", "output_tokens", "latency_s",
                                                              "failed_samples")}})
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
                # Tool calls the model wrote as text and the harness recovered (see agent.recover_tool_calls)
                "recovered_tool_calls": sum(x["recovered_tool_calls"] for x in records),
                # replies with neither a tool call nor text, asked again (see agent.EMPTY_REPLY_RETRIES)
                "empty_replies": sum(x["empty_replies"] for x in records),
                # API failures are reported separately so a rate limit isn't read as a model weakness
                "api_errors": sum(x["api_error"] for x in records),
                # samples lost to API errors while the question still got an answer: each one costs a vote
                "failed_samples": sum(x["failed_samples"] for x in records),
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
            chosen_t = biz["chosen"]["threshold"]  # None when no threshold meets the limit; 0.0 is a valid choice
            ge = guard_effect(records, threshold=args.threshold if chosen_t is None else chosen_t, guard=args.guard)
            summary |= {f"guard/{k2}": v for k2, v in ge.items() if v is not None}
            summary["guard/unverifiable"] = sum(x["guard_verdict"] == "unverifiable" for x in records)
            ev.log_summary(summary)
            write_jsonl(RESULTS / f"{name}_t{t}.jsonl", records)

            lora = lora_artifact(cfg["model_name"])  # a trained LoRA is recorded by its Artifact path (see models.py)
            run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="eval", name=f"eval-{name}-t{t}",
                             config={"model": lora or cfg["model_name"], "preset": key, "glossary": args.glossary,
                                     "vote_n": args.vote, "escalate_threshold": args.threshold, "guard": args.guard,
                                     "max_steps": agent.max_steps, "split": args.split, "trial": t,
                                     "limit": args.limit or 0, "sample": args.sample or 0,
                                     "concurrency": args.concurrency, "git": git_rev(),
                                     "extra_body": cfg.get("extra_body") or {},  # e.g. thinking on
                                     "price_usd_per_m": price_for(cfg["model_name"], PRICES)}, reinit=True)
            if lora:  # lineage: the trained LoRA this evaluation served
                run.use_artifact(lora)
            if SPLIT_ARTIFACTS.get(args.split):  # lineage: the test set this evaluation read
                run.use_artifact(SPLIT_ARTIFACTS[args.split])
            else:
                print(f"WARNING: no dataset Artifact for split {args.split}; the run gets no lineage input")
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
