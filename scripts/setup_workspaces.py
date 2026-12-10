"""Saved workspace views for the demo: one per act, each with its own run set and grouping.

  Demo 1 - Deploy decision     evaluation runs grouped by configuration (preset + glossary): business outcome,
                               年度 guardrail, health (latency, errors, judge)
  Demo 2 - Training            the fine-tuned model's training run (the report shows one model and one run): loss,
                               efficiency (MFU, tokens/s, memory), GPU system metrics
  Demo 3 - Serving benchmark   the fine-tuned 4B and gpt-oss-120b: throughput and latency per concurrency level (the
                               measurements; costs are in the report, re-priced with gpu_prices.json)

Idempotent: a view with the same name is updated in place (same URL), otherwise created.
Usage: python scripts/setup_workspaces.py [--dry-run]
"""
import argparse
import os

from _common import ENTITY, PROJECT, require_entity

TRAINING_RUN = "kvb8s6sr"  # local-Qwen3-4B-Instruct-2507-r8-nockpt-mix-v3.1-s0: the fine-tuned model's training run
SERVING_RUNS = ["nvsd239z", "ajolorlc"]  # serving-bench-vllm-gpt-oss-120b, serving-bench-vllm-qwen3-4b-sft-v3-1


def sys_metric(name: str) -> list[str]:
    """GPU system metrics, under both spellings (system.gpu.0.x in the API, system/gpu.0.x in some app versions);
    only the one that exists draws."""
    return [f"system.gpu.0.{name}", f"system/gpu.0.{name}"]


def views() -> list:
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws
    from wandb_workspaces import expr

    E, P = ENTITY, PROJECT
    deploy = ws.Workspace(
        entity=E, project=P, name="Demo 1 - Deploy decision",
        runset_settings=ws.RunsetSettings(query="eval-", groupby=[expr.Config("preset"), expr.Config("glossary")]),
        sections=[
            ws.Section(name="Business outcome (mean of repeated runs)", is_open=True, panels=[
                wr.BarPlot(title="Safe automation / wrong / escalated",
                           metrics=["biz/automation_rate", "biz/wrong_rate", "biz/escalation_rate"]),
                wr.BarPlot(title="Monthly saving after AI cost (¥)", metrics=["biz/monthly_saving_yen"]),
                wr.ScatterPlot(title="Cost per question vs safe automation", x="biz/usd_per_question",
                               y="biz/automation_rate"),
                wr.BarPlot(title="Execution accuracy", metrics=["accuracy"]),
            ]),
            ws.Section(name="年度 guardrail", is_open=True, panels=[
                wr.BarPlot(title="Safe automation: confidence only vs with guardrail",
                           metrics=["biz_noguard/automation_rate", "biz/automation_rate"]),
                wr.BarPlot(title="What the guardrail did",
                           metrics=["guard/prevented", "guard/false_alarms", "guard/missed"]),
            ]),
            ws.Section(name="Health: latency, errors, judge", is_open=True, panels=[
                wr.BarPlot(title="p95 answer latency (s)", metrics=["latency_p95_s"]),
                wr.BarPlot(title="API errors and truncated turns", metrics=["api_errors", "truncated_turns"]),
                wr.BarPlot(title="Cost per correct answer ($)", metrics=["usd_per_correct"]),
                wr.BarPlot(title="LLM judge vs execution accuracy", metrics=["judge_precision", "judge_recall"]),
            ]),
        ])
    training = ws.Workspace(
        entity=E, project=P, name="Demo 2 - Training the student",
        runset_settings=ws.RunsetSettings(filters=f"Metric('ID') == '{TRAINING_RUN}'"),
        sections=[
            ws.Section(name="Loss", is_open=True, panels=[
                wr.LinePlot(title="Training loss", x="train/global_step", y=["train/loss"]),
                wr.LinePlot(title="Validation loss", x="train/global_step", y=["eval/loss"]),
                wr.BarPlot(title="Best validation loss", metrics=["eval/best_loss"]),
            ]),
            ws.Section(name="Efficiency", is_open=True, panels=[
                wr.BarPlot(title="MFU (median)", metrics=["perf/mfu_median"]),
                wr.BarPlot(title="Tokens/s per GPU", metrics=["perf/tokens_per_s_per_gpu"]),
                wr.BarPlot(title="Peak GPU memory (GiB)", metrics=["perf/max_mem_gib"]),
                wr.LinePlot(title="MFU per logging window", x="train/global_step", y=["perf/mfu"]),
            ]),
            ws.Section(name="GPU (system metrics)", is_open=True, panels=[
                wr.LinePlot(title="GPU utilization (%)", x="_runtime", y=sys_metric("gpu")),
                wr.LinePlot(title="Tensor cores active", x="_runtime", y=sys_metric("pipeTensorActive")),
                wr.LinePlot(title="GPU memory allocated (%)", x="_runtime", y=sys_metric("memoryAllocated")),
                wr.LinePlot(title="GPU power (W)", x="_runtime", y=sys_metric("powerWatts")),
            ]),
        ])
    serving = ws.Workspace(
        entity=E, project=P, name="Demo 3 - Serving benchmark",
        runset_settings=ws.RunsetSettings(filters=f"Metric('ID') in {SERVING_RUNS}"),
        sections=[
            ws.Section(name="Capacity within the 8 s p95 latency limit", is_open=True, panels=[
                wr.BarPlot(title="Total tokens/s at capacity", metrics=["capacity_total_tokens_per_s"]),
                wr.BarPlot(title="Output tokens/s at capacity", metrics=["capacity_output_tokens_per_s"]),
                wr.BarPlot(title="Concurrent requests at capacity", metrics=["capacity_concurrency"]),
            ]),
        ])
    return [deploy, training, serving]


def existing_views() -> dict[str, str]:
    """Display name -> internal view name of this project's saved views."""
    import httpx
    import wandb

    api = wandb.Api(timeout=60)
    q = ("query($p: String!, $e: String!) { project(name: $p, entityName: $e) { "
         "allViews(viewType: \"project-view\", first: 100) { edges { node { name displayName } } } } }")
    r = httpx.post(f"{api.settings['base_url']}/graphql", json={"query": q, "variables": {"p": PROJECT, "e": ENTITY}},
                   auth=("api", api.api_key), timeout=60)
    r.raise_for_status()
    return {e["node"]["displayName"]: e["node"]["name"] for e in r.json()["data"]["project"]["allViews"]["edges"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    require_entity()
    import wandb_workspaces.workspaces as ws
    from wandb_workspaces.workspaces import _view_names

    have = existing_views()
    for view in views():
        if args.dry_run:
            print(f"would save: {view.name} ({len(view.sections)} sections, "
                  f"{sum(len(s.panels) for s in view.sections)} panels){' [update]' if view.name in have else ''}")
            continue
        if view.name in have:  # update in place: keep the saved view's identity, replace its content
            url = (f"{os.environ['WANDB_APP_URL']}/{ENTITY}/{PROJECT}"
                   f"?nw={_view_names._internal_name_to_url_query_str(have[view.name])}")
            saved = ws.Workspace.from_url(url)
            saved.sections, saved.runset_settings = view.sections, view.runset_settings
            view = saved
        view.save()
        print(f"saved: {view.name} -> {view.url}")


if __name__ == "__main__":
    main()
