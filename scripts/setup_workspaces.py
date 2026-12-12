"""Saved workspace views for the demo: one per act, each with its own run set and grouping.

  Demo 1 - Deploy decision     evaluation runs grouped by configuration (preset + glossary): business outcome,
                               年度 guardrail, health (latency, errors, judge)
  Demo 2 - Training the student
                               the fine-tuned model's training run on CoreWeave Serverless SFT (the report shows one
                               model and one run): loss, learning rate, grad norm, throughput, memory, GPU metrics
  Demo 3 - Serving benchmark   the fine-tuned 4B and gpt-oss-120b: throughput and latency per concurrency level (the
                               measurements; costs are in the report, re-priced with selfhosted/gpu_prices.json)

Idempotent: a view with the same name is updated in place (same URL), otherwise created.
Usage: python scripts/setup_workspaces.py [--dry-run]

A saved view is a named layout of the project workspace: a run set (which runs, and how they are grouped) and
sections of panels. They are built in code with the wandb_workspaces library, whose report panel classes double as
workspace panels; the metric names are the keys the evaluation, training and serving-benchmark runs log.
"""
import argparse
import os

from _common import ENTITY, PROJECT, require_entity
from report_figures import TRAINING_RUN  # the fine-tuned model's training run (CoreWeave Serverless SFT)

SERVING_RUNS = ["nvsd239z", "ajolorlc"]  # serving-bench-vllm-gpt-oss-120b, serving-bench-vllm-qwen3-4b-sft-v3-1


def worker_gpu(name: str) -> str:
    """A GPU system metric of the training run, as a pattern: the training job logs it keyed by its worker
    (system.gpu.0.<name>/l:<worker>; system/gpu.0.x in some app versions). Unkeyed values come from the Mac's
    client, which only submitted the job."""
    # system, then . or /, then gpu.0.<name>, then the "/" that starts the worker key: only keyed values match
    return rf"^system[./]gpu\.0\.{name}/"


def views() -> list:
    """The three saved views, in the order of the demo."""
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws
    from wandb_workspaces import expr

    E, P = ENTITY, PROJECT
    # query: the run-name search box (every evaluation run). Grouping by preset and glossary makes each
    # configuration one line or bar: the mean of its repeated runs.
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
    step = "sft/gradient_step"  # the training job logs one row per step against this axis
    # exponential smoothing (0.8) for the noisy per-step curves, with the raw line still drawn
    smooth = {"smoothing_factor": 0.8, "smoothing_type": "exponential", "smoothing_show_original": True}
    training = ws.Workspace(
        entity=E, project=P, name="Demo 2 - Training the student",
        runset_settings=ws.RunsetSettings(filters=f"Metric('ID') == '{TRAINING_RUN}'"),  # one run, by its run ID
        sections=[
            ws.Section(name="Loss", is_open=True, panels=[
                wr.LinePlot(title="Training loss", x=step, y=["sft/loss/train"], **smooth),
                wr.LinePlot(title="Learning rate", x=step, y=["sft/loss/learning_rate"]),
                wr.LinePlot(title="Gradient norm", x=step, y=["sft/loss/grad_norm"], **smooth),
            ]),
            ws.Section(name="Throughput and memory", is_open=True, panels=[
                wr.LinePlot(title="Tokens per second", x=step, y=["sft/throughput/train_logical_tok_per_s"], **smooth),
                wr.LinePlot(title="Tokens per step: all, and the ones the loss is on", x=step,
                            y=["sft/data/gradient_step_nonpadding_logical_tokens",
                               "sft/data/gradient_step_loss_bearing_tokens"]),
                wr.LinePlot(title="Peak GPU memory (bytes)", x=step, y=["sft/pipeline/peak_memory_bytes"]),
                wr.LinePlot(title="Time per step (s)", x=step, y=["sft/pipeline/schedule_wall_s"], **smooth),
            ]),
            # system metrics have no training step, so they are drawn against wall-clock time
            ws.Section(name="GPU (system metrics of the training worker)", is_open=True, panels=[
                wr.LinePlot(title="GPU utilization (%)", x="WallTime", metric_regex=worker_gpu("gpu")),
                wr.LinePlot(title="SMs active (%)", x="WallTime", metric_regex=worker_gpu("smActive")),
                wr.LinePlot(title="Tensor cores active (%)", x="WallTime", metric_regex=worker_gpu("pipeTensorActive")),
                wr.LinePlot(title="Memory bandwidth in use (%)", x="WallTime", metric_regex=worker_gpu("dramActive")),
                wr.LinePlot(title="GPU memory allocated (%)", x="WallTime", metric_regex=worker_gpu("memoryAllocated")),
                wr.LinePlot(title="GPU power (W)", x="WallTime", metric_regex=worker_gpu("powerWatts")),
            ]),
        ])
    serving = ws.Workspace(
        entity=E, project=P, name="Demo 3 - Serving benchmark",
        runset_settings=ws.RunsetSettings(filters=f"Metric('ID') in {SERVING_RUNS}"),  # the two benchmark runs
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
    # GraphQL: the project's saved workspace views (viewType project-view, at most 100). name is the internal name,
    # displayName the one the UI shows; basic auth with user "api" and the API key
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
    from wandb_workspaces.workspaces import _view_names  # private helper: internal view name -> URL query value

    have = existing_views()
    for view in views():
        if args.dry_run:
            print(f"would save: {view.name} ({len(view.sections)} sections, "
                  f"{sum(len(s.panels) for s in view.sections)} panels){' [update]' if view.name in have else ''}")
            continue
        if view.name in have:  # update in place: keep the saved view's identity, replace its content
            url = (f"{os.environ['WANDB_APP_URL']}/{ENTITY}/{PROJECT}"
                   f"?nw={_view_names._internal_name_to_url_query_str(have[view.name])}")
            saved = ws.Workspace.from_url(url)  # the saved view, by its nw= URL
            saved.sections, saved.runset_settings = view.sections, view.runset_settings
            view = saved
        view.save()
        print(f"saved: {view.name} -> {view.url}")


if __name__ == "__main__":
    main()
