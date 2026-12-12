"""Alerts as W&B Automations: regression gates on the evaluation runs, each with an ARIA prompt.

Thresholds come from the report's evaluations on W&B Inference (2026-12-11). The accuracy and escalation gates sit
about two standard errors from the mean, so normal run-to-run noise doesn't fire them:

  deployed configuration (gpt-oss-120b + glossary), 3 runs of 117 questions:
    accuracy 98.3-99.1% (mean 98.6%, SE 1.1 points)       -> alert below 96%
    escalation 0.9-1.7% (mean 1.1%, SE 1.0 point)          -> alert above 3% (4 or more of 117)
    年度 guardrail blocked 0, 0 and 2 answers                -> alert above 2
    p95 answer latency 10.5-16.7 s (6 concurrent requests)  -> alert above 25 s
  every evaluation: 0 API errors in 32 runs                 -> alert on any
  LLM judge (gpt-oss-120b) precision 0.60-0.78 (3 runs)     -> alert below 0.40
  any run that fails                                        -> diagnose it

SE above is the binomial standard error of one 117-question run, sqrt(p(1 - p) / 117): for accuracy
sqrt(0.986 x 0.014 / 117) = 1.1 points, and 98.6% - 2 x 1.1 = 96.4%; for escalation 1.1% + 2 x 1.0 = 3.1%. From the
edge of the range: (98.3 - 96) / 1.1 = 2.1 and (3 - 1.7) / 1.0 = 1.3 standard errors. The judge's precision rests on
9 or 10 flagged answers a run (SE about 0.15), so its gate is set wider.

An automation is an event in this project (a run's metric meets a condition, or a run fails) and an action; the metric
gates also filter on the run name. The metrics are summary keys run_eval.py logs on every evaluation run (accuracy,
biz/escalation_rate, guard/blocked, latency_p95_s, api_errors, judge_precision). That makes 7 automations: 6 metric
gates and the failed-run alert.

The action is ARIA (W&B's assistant) with a prompt that says what fired, the baseline, and what to compare. Slack
(SendNotification) needs a Slack integration on the team; add one and switch the action when it exists.
Idempotent: an automation that already exists (same name) is left alone; with --replace it is deleted and created
again, so changed thresholds and prompts take effect.

Usage: python scripts/setup_alerts.py [--dry-run] [--replace]
"""
import argparse

from _common import ENTITY, PROJECT, require_entity

# The deployed configuration's factory-test runs: eval-gpt-oss-120b-glossary-n3-t<trial>. The unseen-database runs
# (eval-...-n3-<test set>-t<trial>) score on another scale, so "-n3-t" leaves them out.
DEPLOYED = "gpt-oss-120b-glossary-n3-t"
# the context every ARIA prompt starts with: the project, the test set and the deployed configuration
BASE = (f"Project {ENTITY}/{PROJECT}: a Japanese text-to-SQL assistant evaluated on 117 held-out factory questions "
        "(3 sampled answers per question, every model served by W&B Inference; the deployed configuration is "
        "gpt-oss-120b with the business-calendar glossary and the 年度 guardrail). A re-run keeps its run name: "
        "compare with the newest run of each name. ")
FAILED_RUN = "runs: failed run"  # the one automation on a run's state; alerts() makes the metric gates


def alerts():
    """The metric gates, each (name, description, filter, ARIA prompt).

    A filter combines a run-name condition with a metric condition (&): a run matches when its name matches and a
    logged value of the metric crosses the threshold.
    """
    from wandb.automations import RunEvent

    deployed = RunEvent.name.contains(DEPLOYED)  # the deployed configuration's factory-test runs
    evals = RunEvent.name.contains("eval-")  # every evaluation run (run_eval.py names them eval-<config>-t<trial>)
    return [
        ("deploy-gate: accuracy",
         "Deployed configuration's execution accuracy fell below 96% (baseline 98.3-99.1%).",
         deployed & (RunEvent.metric("accuracy") < 0.96),
         BASE + "An evaluation run of the deployed configuration scored below 96% execution accuracy. Baseline: 98.6% "
         "(98.3-99.1%) over 3 runs (eval-gpt-oss-120b-glossary-n3-t0..t2). Compare the run with the baseline: "
         "accuracy by question category (per_question table, column category), failure types (failure_type), and "
         "the config (model, glossary, git). Say which categories dropped, whether the cause looks like the model, "
         "the prompt or the data, and what to check first."),
        ("deploy-gate: escalations",
         "Deployed configuration sends more than 3% of questions to an analyst (baseline 0.9-1.7%).",
         deployed & (RunEvent.metric("biz/escalation_rate") > 0.03),
         BASE + "An evaluation run of the deployed configuration escalated more than 3% of questions to an analyst "
         "(baseline 1.1%, range 0.9-1.7%: 1 or 2 of 117). Each escalation costs about 30 minutes of analyst time. "
         "Compare confidence and escalation_reason in the per_question table with the baseline runs: did agreement "
         "between the 3 samples drop (low_confidence), or did the 年度 guardrail block more (calendar_guard)? Name "
         "the question categories that newly escalate and suggest the next step."),
        ("deploy-gate: guardrail blocks",
         "The 年度 guardrail blocked more than 2 answers of the deployed configuration (baseline 0, 0 and 2).",
         deployed & (RunEvent.metric("guard/blocked") > 2),
         BASE + "The 年度 guardrail blocked more than 2 confident answers of the deployed configuration, which had 0, 0 "
         "and 2 blocked in its 3 baseline runs. List the blocked questions (per_question rows whose guard_verdict is "
         "mismatch) with the date range of their SQL against the period in the question, and check whether the "
         "glossary, the model or the code changed (config model, glossary, git)."),
        ("deploy-gate: p95 latency",
         "Deployed configuration's p95 answer latency is above 25 s (baseline 10.5-16.7 s).",
         deployed & (RunEvent.metric("latency_p95_s") > 25),
         BASE + "The deployed configuration's p95 answer latency went above 25 s (baseline 10.5-16.7 s on W&B "
         "Inference at 6 concurrent requests). Check the concurrency in the run config, and compare steps and tool "
         "calls per answer and the empty_replies count with the baseline runs: is the endpoint slower, or is the "
         "agent taking more steps?"),
        ("eval: API errors",
         "An evaluation run had failed model requests, so its numbers aren't comparable.",
         evals & (RunEvent.metric("api_errors") > 0),
         BASE + "An evaluation run logged API errors: W&B Inference failed requests (rate limits or server errors), so "
         "this run's accuracy and cost are not comparable with the others. Identify the run, the number of errors "
         "and the model (config model and preset), and recommend whether to re-run it, at lower concurrency if the "
         "errors were rate limits."),
        ("eval: judge precision",
         "The LLM judge behind the likely-wrong tag flags too many right answers (baseline precision 0.60-0.78).",
         evals & (RunEvent.metric("judge_precision") < 0.40),
         BASE + "The LLM judge used for the likely-wrong tag (gpt-oss-120b judging each answer) scored precision below "
         "0.40 against execution accuracy (baseline 0.60-0.78, recall 0.35-0.46, on 3 runs of the 27B without "
         "fine-tuning). Low precision means analysts review answers that were right. Show the false alarms "
         "(per_question rows where judge_flagged is true and correct is true) and suggest how to tighten the "
         "judge's instructions."),
    ]


def existing_automations(api) -> dict[str, str]:
    """Automation name -> ID on this project, read through GraphQL: api.automations() lists none on this server
    (checked 2026-12-09 on Forge, wandb 0.31.3), which would make re-runs create duplicates."""
    import httpx

    # W&B's GraphQL schema stores automations as a project's "triggers"
    q = "query($p: String!, $e: String!) { project(name: $p, entityName: $e) { triggers { id name } } }"
    # base_url: the API host the SDK is set up for; basic auth with user "api" and the API key
    r = httpx.post(f"{api.settings['base_url']}/graphql", json={"query": q, "variables": {"p": PROJECT, "e": ENTITY}},
                   auth=("api", api.api_key), timeout=60)
    r.raise_for_status()
    return {t["name"]: t["id"] for t in r.json()["data"]["project"]["triggers"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="build and print the automations without creating them")
    ap.add_argument("--replace", action="store_true", help="delete and re-create the ones that already exist")
    args = ap.parse_args()
    require_entity()
    import wandb
    from wandb.automations import OnRunMetric, OnRunState, RunEvent, SendPromptToAria

    api = wandb.Api(timeout=60)
    project = api.project(PROJECT, entity=ENTITY)  # the scope: the events of this project's runs
    existing = existing_automations(api)
    # OnRunMetric: the event "a run in the project logs a metric that meets the filter"
    plans = [(n, d, OnRunMetric(scope=project, filter=f), p) for n, d, f, p in alerts()]
    # OnRunState: the event "a run's state changes"; here, to failed
    plans.append((FAILED_RUN, "Any run in the project fails: diagnose it.",
                  OnRunState(scope=project, filter=RunEvent.state.in_(["failed"])),
                  BASE + "A run in this project failed. Read its logs (output.log) and config, say what failed (code, "
                  "data, the model endpoint, or the training job) and the most likely fix."))
    for name, desc, event, prompt in plans:
        if name in existing and not args.replace:
            print(f"exists, left alone: {name}")
            continue
        if args.dry_run:
            print(f"would {'replace' if name in existing else 'create'}: {name} | {event.event_type} | "
                  f"prompt {len(prompt.encode())} bytes")
            continue
        if name in existing:
            api.delete_automation(existing[name])
        # event >> action makes the automation: when the event fires, ARIA gets the prompt
        a = api.create_automation(event >> SendPromptToAria(prompt=prompt), name=name, description=desc)
        print(f"{'replaced' if name in existing else 'created'}: {a.name} (enabled={a.enabled})")


if __name__ == "__main__":
    main()
