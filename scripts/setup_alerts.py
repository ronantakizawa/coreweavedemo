"""Alerts as W&B Automations: regression gates on the evaluation and training runs, each with an ARIA prompt.

Thresholds come from what the pipeline measured (results of 2026-12-09). The accuracy and escalation gates sit about
two standard errors from the mean, which is 1.5 to 1.75 standard errors beyond the edge of the measured range, so
normal run-to-run noise doesn't fire them:

  deployed configuration (gpt-oss-120b + glossary), 3 runs of 117 questions:
    accuracy 93.2-94.9% (mean 94.3%, SE 2.1 points)      -> alert below 90%
    escalation 9.4-11.1% (mean 10.3%, SE 2.8 points)      -> alert above 16%
    年度 guardrail blocked 0 answers                        -> alert on any block (a new date-range failure)
    p95 answer latency 23-27 s (one H200, 16 concurrent)  -> alert above 40 s
  every evaluation: 0 API errors in 16 runs                -> alert on any
  LLM judge precision 0.88 (3 runs)                       -> alert below 0.80
  LoRA training MFU, average of the last 5 windows >= 7.4% in every run -> alert below 6%
  any run that fails                                       -> diagnose it

SE above is the binomial standard error of one 117-question run, sqrt(p(1 - p) / 117): for accuracy
sqrt(0.943 x 0.057 / 117) = 2.1 points, and 94.3% - 2 x 2.1 = 90.1%; for escalation 10.3% + 2 x 2.8 = 15.9%.
From the edge of the range: (93.2 - 90) / 2.1 = 1.5 and (16 - 11.1) / 2.8 = 1.75 standard errors.

An automation is an event in this project (a run's metric meets a condition, or a run fails) and an action; the metric
gates also filter on the run name. The metrics are summary keys run_eval.py logs on every evaluation run (accuracy,
biz/escalation_rate, guard/blocked, latency_p95_s, api_errors, judge_precision), and perf/mfu, which the local LoRA
training runs log (selfhosted/train_sft_local.py). That makes 8 automations: 7 metric gates and the failed-run alert.

The action is ARIA (W&B's assistant) with a prompt that says what fired, the baseline, and what to compare. Slack
(SendNotification) needs a Slack integration on the team; add one and switch the action when it exists.
Idempotent: an automation that already exists (same name) is left alone.

Usage: python scripts/setup_alerts.py [--dry-run]
"""
import argparse

from _common import ENTITY, PROJECT, require_entity

DEPLOYED = "gpt-oss-120b-glossary"  # matches eval-vllm-gpt-oss-120b-glossary-n3-t* and the W&B Inference preset's runs
# the context every ARIA prompt starts with: the project, the test set and the deployed configuration
BASE = (f"Project {ENTITY}/{PROJECT}: a Japanese text-to-SQL assistant evaluated on 117 held-out factory questions "
        "(3 sampled answers per question; the deployed configuration is gpt-oss-120b with the business-calendar "
        "glossary and the 年度 guardrail). ")


def alerts():
    """The metric gates, each (name, description, filter, ARIA prompt).

    A filter combines a run-name condition with a metric condition (&): a run matches when its name matches and a
    logged value of the metric crosses the threshold.
    """
    from wandb.automations import RunEvent

    deployed = RunEvent.name.contains(DEPLOYED)  # the deployed configuration's evaluation runs
    evals = RunEvent.name.contains("eval-")  # every evaluation run (run_eval.py names them eval-<config>-t<trial>)
    return [
        ("deploy-gate: accuracy below 90%",
         "Deployed configuration's execution accuracy fell below 90% (baseline 93.2-94.9%).",
         deployed & (RunEvent.metric("accuracy") < 0.90),
         BASE + "An evaluation run of the deployed configuration scored below 90% execution accuracy. Baseline: 94.3% "
         "(93.2-94.9%) over 3 runs (eval-vllm-gpt-oss-120b-glossary-n3-t0..t2). Compare the run with the baseline: "
         "accuracy by question category (per_question table, column category), failure types (failure_type), and "
         "the config (model, glossary, git). Say which categories dropped, whether the cause looks like the model, "
         "the prompt, the data or the serving stack, and what to check first."),
        ("deploy-gate: escalations above 16%",
         "Deployed configuration sends more than 16% of questions to an analyst (baseline 9.4-11.1%).",
         deployed & (RunEvent.metric("biz/escalation_rate") > 0.16),
         BASE + "An evaluation run of the deployed configuration escalated more than 16% of questions to an analyst "
         "(baseline 10.3%, range 9.4-11.1%). Each escalation costs about 30 minutes of analyst time. Compare "
         "confidence and escalation_reason in the per_question table with the baseline runs: did agreement between "
         "the 3 samples drop (low_confidence), or did the 年度 guardrail block more (calendar_guard)? Name the "
         "question categories that newly escalate and suggest the next step."),
        ("deploy-gate: guardrail blocked an answer",
         "The 年度 guardrail blocked an answer of the deployed configuration, which had no date-range errors.",
         deployed & (RunEvent.metric("guard/blocked") > 0),
         BASE + "The 年度 guardrail blocked at least one confident answer of the deployed configuration, which made no "
         "date-range errors in its 3 baseline runs. List the blocked questions (per_question rows whose guard_verdict "
         "is mismatch) with the date range of their SQL against the period in the question, and check whether the "
         "glossary, the model or the code changed (config model, glossary, git)."),
        ("deploy-gate: p95 latency above 40 s",
         "Deployed configuration's p95 answer latency is above 40 s (baseline 23-27 s).",
         deployed & (RunEvent.metric("latency_p95_s") > 40),
         BASE + "The deployed configuration's p95 answer latency went above 40 s (baseline 23-27 s on one H200 with "
         "vLLM at 16 concurrent requests). Check the concurrency and the server in the run config, compare steps and "
         "tool calls per answer with the baseline runs, and compare with the serving benchmark runs "
         "(serving-bench-*): is the server overloaded or is the agent taking more steps?"),
        ("eval: API errors",
         "An evaluation run had failed model requests, so its numbers aren't comparable.",
         evals & (RunEvent.metric("api_errors") > 0),
         BASE + "An evaluation run logged API errors: the model server failed requests, so this run's accuracy and "
         "cost are not comparable with the others. Identify the run, the number of errors and the server (config "
         "model and preset), and recommend whether to re-run it after checking the server."),
        ("eval: judge precision below 0.80",
         "The LLM judge behind the likely-wrong tag flags too many right answers (baseline precision 0.88).",
         evals & (RunEvent.metric("judge_precision") < 0.80),
         BASE + "The LLM judge used for the likely-wrong tag scored precision below 0.80 against execution accuracy "
         "(baseline 0.88, recall 0.91-0.95). Low precision means analysts review answers that were right. Show the "
         "false alarms (per_question rows where judge_flagged is true and correct is true) and suggest how to "
         "tighten the judge's instructions."),
        ("training: MFU regression",
         "A LoRA training run's MFU (average of the last 5 windows) fell below 6% (baseline at least 7.4%).",
         # local-: the LoRA runs on our own GPU (train_sft_local.py); avg(5): one slow window alone doesn't fire it
         RunEvent.name.contains("local-") & (RunEvent.metric("perf/mfu").avg(5) < 0.06),
         BASE + "A LoRA training run of the 4B student on one H200 is running below 6% MFU (average of the last 5 "
         "logging windows; baseline runs never dropped below 7.4%, median 8.1-8.6% with gradient checkpointing and "
         "11.6-11.9% without). Compare its config (batch, max_len, gradient checkpointing, lora_r) and GPU system "
         "metrics with the baseline runs local-Qwen3-4B-Instruct-2507-r*-s*, and say what changed."),
    ]


def existing_names(api) -> set[str]:
    """Automation names on this project, read through GraphQL: api.automations() lists none on this server
    (checked 2026-12-09 on Forge, wandb 0.31.3), which would make re-runs create duplicates."""
    import httpx

    # W&B's GraphQL schema stores automations as a project's "triggers"
    q = "query($p: String!, $e: String!) { project(name: $p, entityName: $e) { triggers { name } } }"
    # base_url: the API host the SDK is set up for (Forge here); basic auth with user "api" and the API key
    r = httpx.post(f"{api.settings['base_url']}/graphql", json={"query": q, "variables": {"p": PROJECT, "e": ENTITY}},
                   auth=("api", api.api_key), timeout=60)
    r.raise_for_status()
    return {t["name"] for t in r.json()["data"]["project"]["triggers"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="build and print the automations without creating them")
    args = ap.parse_args()
    require_entity()
    import wandb
    from wandb.automations import OnRunMetric, OnRunState, RunEvent, SendPromptToAria

    api = wandb.Api(timeout=60)
    project = api.project(PROJECT, entity=ENTITY)  # the scope: the events of this project's runs
    existing = existing_names(api)
    # OnRunMetric: the event "a run in the project logs a metric that meets the filter"
    plans = [(n, d, OnRunMetric(scope=project, filter=f), p) for n, d, f, p in alerts()]
    # OnRunState: the event "a run's state changes"; here, to failed
    plans.append(("runs: failed run", "Any run in the project fails: diagnose it.",
                  OnRunState(scope=project, filter=RunEvent.state.in_(["failed"])),
                  BASE + "A run in this project failed. Read its logs (output.log) and config, say what failed (code, "
                  "data, model server, GPU or out of memory) and the most likely fix."))
    for name, desc, event, prompt in plans:
        if name in existing:
            print(f"exists, left alone: {name}")
            continue
        if args.dry_run:
            print(f"would create: {name} | {event.event_type} | prompt {len(prompt.encode())} bytes")
            continue
        # event >> action makes the automation: when the event fires, ARIA gets the prompt
        a = api.create_automation(event >> SendPromptToAria(prompt=prompt), name=name, description=desc)
        print(f"created: {a.name} (enabled={a.enabled})")


if __name__ == "__main__":
    main()
