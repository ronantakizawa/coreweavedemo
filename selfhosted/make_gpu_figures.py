"""Deck figures on GPU utilization and MFU, from the Nebius GPU telemetry and the W&B training runs.

Reads results/gpu_telemetry/nebius_dcgm.csv (written by selfhosted/export_gpu_telemetry.py), the training runs' MFU,
throughput and peak memory from W&B, and the pipeline's step times from results/logs. Writes 3200x1800 PNGs (light
background) to selfhosted/figures/, each with a CSV of the numbers it shows:

  1. gpu_training_efficiency: tensor-core activity, MFU, throughput and peak memory per training configuration
  2. gpu_training_timeline:   the eight LoRA runs on ja-sql-gpu-dev: SM and tensor-core activity, GPU memory
  3. gpu_serving_night:       the serving VM's night: setup, the pipeline, then three idle hours

Style: the dataviz reference palette (light), single-measure panels instead of dual axes, thin marks.
Needs matplotlib. Usage: python selfhosted/make_gpu_figures.py
"""
import csv
import re
import statistics as st
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import wandb  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))  # the shared helpers stay in scripts/
from _common import ENTITY, PROJECT, RESULTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "selfhosted" / "figures"
TELEMETRY = RESULTS / "gpu_telemetry" / "nebius_dcgm.csv"
LOGS = RESULTS / "logs"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, QUIET, WASH, SERIOUS = "#2a78d6", "#eb6834", "#c3c2b7", "#f0efec", "#ec835a"
PX = 72 / 100  # points per pixel at the 100-dpi design size (16 x 9 in = 1600 x 900 px); saved at 2x
H200_GIB = 143771 / 1024  # nvidia-smi memory.total on these VMs
GPU_USD_PER_HOUR = 5.40  # gpu_prices.json, Nebius H200 on-demand
UTC = timezone.utc


def setup_style() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    sans = next((n for n in ("Helvetica Neue", "Helvetica", "Arial") if n in have), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": [sans, "DejaVu Sans"], "font.size": 13, "text.color": INK,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 1 * PX, "axes.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 1 * PX, "grid.linestyle": "-",
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.color": INK2, "ytick.color": MUTED,
        "xtick.labelsize": 12, "ytick.labelsize": 12,
    })


def header(fig, title: str, subtitle: str, note: str) -> None:
    fig.text(0.045, 0.925, title, fontsize=22, weight="bold", color=INK, va="baseline")
    fig.text(0.045, 0.88, subtitle, fontsize=13.5, color=INK2, va="baseline")
    fig.text(0.045, 0.035, note, fontsize=10.5, color=MUTED, va="baseline")


def column(ax, x: float, width_px: float, height: float, color: str, r_px: float = 4) -> None:
    """A column with a 4px rounded data-end and a square baseline. Axis limits must be final."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    w = width_px / abs(x1 - x0)
    rx, ry = min(r_px / abs(x1 - x0), w / 2), min(r_px / abs(y1 - y0), height)
    k, left, right = 0.5523, x - w / 2, x + w / 2
    verts = [(left, 0), (left, height - ry), (left, height - ry + k * ry), (left + rx - k * rx, height),
             (left + rx, height), (right - rx, height), (right - rx + k * rx, height),
             (right, height - ry + k * ry), (right, height - ry), (right, 0), (left, 0)]
    codes = [MPath.MOVETO, MPath.LINETO] + [MPath.CURVE4] * 3 + [MPath.LINETO] + [MPath.CURVE4] * 3 + \
            [MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def telemetry(vm: str, a: datetime, b: datetime) -> dict[str, list[tuple[float, float]]]:
    """metric -> [(unix, value)] for one VM between a and b"""
    out: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with TELEMETRY.open() as f:
        for r in csv.DictReader(f):
            if r["vm"] == vm and a.timestamp() <= float(r["unix"]) <= b.timestamp():
                out[r["metric"]].append((float(r["unix"]), float(r["value"])))
    return {k: sorted(v) for k, v in out.items()}


def training_runs() -> list[dict]:
    """The v1 training grid and its smoke run on ja-sql-gpu-dev. v2 ran on the other VM with other data, so it isn't
    comparable here. A run's window ends at its last heartbeat: after the last logged step the process still holds
    the GPU while it saves and uploads the adapter."""
    api = wandb.Api(timeout=60)
    runs = []
    for r in api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": {"$regex": "^(local|smoke)-"}}):
        if "sandbox-superseded" in r.tags or r.config.get("data", "").startswith(("sft-gold-v2", "sft-mix")):
            continue
        tps = [h["perf/tokens_per_s_per_gpu"] for h in r.scan_history(keys=["perf/tokens_per_s_per_gpu"], page_size=1000)
               if h.get("perf/tokens_per_s_per_gpu")]
        ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()  # noqa: E731
        smoke = r.name.startswith("smoke-")
        runs.append({"name": r.name, "smoke": smoke, "r": r.config["lora_r"], "ckpt": not r.config.get("no_grad_ckpt"),
                     "start": ts(r.created_at), "end": ts(r._attrs["heartbeatAt"]),
                     **({} if smoke else {"mfu": 100 * r.summary["perf/mfu_median"], "tps": st.median(tps),
                                          "mem": r.summary["perf/max_mem_gib"],
                                          "tensor": r.summary["nebius/tensor_active_pct_mean"]})})
    return sorted(runs, key=lambda x: x["start"])


def config_label(r: int, ckpt: bool) -> str:
    return f"Rank {r}\nckpt {'on' if ckpt else 'off'}"


def fig_training_efficiency(runs: list[dict]) -> None:
    configs = [(8, True), (32, True), (8, False)]
    rows = []
    for r, ckpt in configs:
        g = [x for x in runs if x["r"] == r and x["ckpt"] == ckpt and not x["smoke"]]
        rows.append({"configuration": config_label(r, ckpt).replace("\n", ", "), "runs": len(g),
                     "tensor_active_pct": st.mean(x["tensor"] for x in g), "mfu_pct": st.mean(x["mfu"] for x in g),
                     "tokens_per_s": st.mean(x["tps"] for x in g), "peak_mem_gib": st.mean(x["mem"] for x in g)})
    speedup = rows[2]["tokens_per_s"] / st.mean(x["tokens_per_s"] for x in rows[:2])
    fig = plt.figure(figsize=(16, 9))
    header(fig, f"Same tensor-core time, {speedup:.1f}× the training: gradient checkpointing off",
           "Qwen3-4B LoRA fine-tuning on one NVIDIA H200 (Nebius). ckpt: gradient checkpointing, which spends "
           "tensor-core time recomputing activations to save memory.",
           "Tensor cores active: NVIDIA DCGM PIPE_TENSOR_ACTIVE from Nebius monitoring, averaged over each run's "
           "training window. MFU: model FLOPs / (time × 989.5 TFLOPS dense BF16), logged to W&B.\n"
           f"Mean of {', '.join(str(x['runs']) for x in rows)} runs (seeds); W&B project "
           "ronantakizawa-demo/ja-text2sql, runs local-*; data: selfhosted/figures/gpu_training_efficiency.csv")
    panels = [("Tensor cores active", "% of time", "tensor_active_pct", (0, 20), lambda v: f"{v:.1f}%"),
              ("MFU", "% of H200 peak", "mfu_pct", (0, 20), lambda v: f"{v:.1f}%"),
              ("Throughput", "tokens/s", "tokens_per_s", (0, 8000), lambda v: f"{v:,.0f}"),
              ("Peak GPU memory", "GiB", "peak_mem_gib", (0, 150), lambda v: f"{v:.1f}")]
    for i, (title, unit, key, ylim, fmt) in enumerate(panels):
        ax = fig.add_axes([0.06 + i * 0.235, 0.2, 0.19, 0.55])
        ax.set_xlim(-0.6, 2.6); ax.set_ylim(*ylim)
        ax.set_xticks(range(3), [config_label(*c) for c in configs], fontsize=11.5)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        if key == "tokens_per_s":
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.text(0, 1.1, title, transform=ax.transAxes, fontsize=15, weight="bold", color=INK)
        ax.text(0, 1.04, unit, transform=ax.transAxes, fontsize=12, color=INK2)
        if key == "peak_mem_gib":
            ax.axhline(H200_GIB, color=AXIS, linewidth=1 * PX, zorder=2)
            ax.text(2.6, H200_GIB + 3, f"H200 memory {H200_GIB:.0f} GiB", ha="right", fontsize=11, color=INK2)
        for j, row in enumerate(rows):
            column(ax, j, 24, row[key], BLUE if j == 2 else QUIET)
            ax.text(j, row[key] + (ylim[1] - ylim[0]) * 0.02, fmt(row[key]), ha="center", va="bottom",
                    fontsize=13, color=INK if j == 2 else INK2, weight="bold" if j == 2 else "normal")
    save(fig, "gpu_training_efficiency", rows)


def fig_training_timeline(runs: list[dict]) -> None:
    grid = [r for r in runs if not r["smoke"]]
    a = datetime.fromtimestamp(runs[0]["start"] - 20, UTC)
    b = datetime.fromtimestamp(runs[-1]["end"] + 20, UTC)
    t = telemetry("ja-sql-gpu-dev", a, b)
    t0 = grid[0]["start"]
    m = lambda ts: (ts - t0) / 60  # noqa: E731  minutes since the first training run started
    fig = plt.figure(figsize=(16, 9))
    header(fig, f"Eight LoRA training runs on one H200 in {m(grid[-1]['end']):.0f} minutes",
           "ja-sql-gpu-dev (Nebius, NVIDIA H200), Dec 8. Rank 8 and 32 with gradient checkpointing (ckpt), and rank 8 "
           "without it: memory 21 -> 55 GiB, tensor-core activity unchanged.",
           "NVIDIA DCGM counters every ~20 s from Nebius monitoring (SM_ACTIVE, PIPE_TENSOR_ACTIVE, FB_USED); run "
           "windows from W&B (creation to last heartbeat). Data: selfhosted/figures/gpu_training_timeline.csv")
    top = fig.add_axes([0.06, 0.4, 0.86, 0.34]); bottom = fig.add_axes([0.06, 0.12, 0.86, 0.19])
    for ax in (top, bottom):
        ax.set_xlim(m(a.timestamp()), m(b.timestamp()))
        for r in runs:
            ax.axvspan(m(r["start"]), m(r["end"]), color=WASH, zorder=0, linewidth=0)
    for r in runs:
        label = "smoke" if r["smoke"] else f"r{r['r']}" + ("" if r["ckpt"] else " no ckpt")
        top.text((m(r["start"]) + m(r["end"])) / 2, 102, label, ha="center", va="bottom", fontsize=11.5,
                 color=INK if not r["ckpt"] else INK2, weight="bold" if not r["ckpt"] and not r["smoke"] else "normal")
    top.set_ylim(0, 100); top.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    for key, color, name in (("sm_active_pct", BLUE, "SMs active"), ("tensor_active_pct", ORANGE, "Tensor cores active")):
        xs, ys = zip(*[(m(ts), v) for ts, v in t[key]])
        top.plot(xs, ys, color=color, linewidth=2 * PX * 1.4, solid_joinstyle="round", solid_capstyle="round",
                 zorder=3, label=name)
    fig.legend(*top.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.04, 0.865), ncol=2,
               frameon=False, fontsize=12.5, handlelength=1.6)
    xs, ys = zip(*[(m(ts), v) for ts, v in t["mem_used_gib"]])
    bottom.plot(xs, ys, color=BLUE, linewidth=2 * PX * 1.4, solid_joinstyle="round", zorder=3)
    bottom.set_ylim(0, 75); bottom.set_yticks([0, 25, 50, 75], ["0", "25", "50", "75 GiB"])
    bottom.text(0, 1.06, "GPU memory in use", transform=bottom.transAxes, fontsize=13, weight="bold")
    bottom.set_xlabel("minutes since the first run started", fontsize=12, color=INK2)
    top.tick_params(labelbottom=False)
    rows = [{"minutes": round(m(ts), 3), "time_utc": datetime.fromtimestamp(ts, UTC).isoformat(),
             **{k: dict(t[k]).get(ts) for k in ("sm_active_pct", "tensor_active_pct", "mem_used_gib")}}
            for ts, _ in t["sm_active_pct"]]
    save(fig, "gpu_training_timeline", rows)


def step_times(log: Path) -> list[datetime]:
    """the '===== HH:MM:SS' step lines of a pipeline log (VM clock, UTC), on Dec 8"""
    out = []
    for line in log.read_text(errors="replace").splitlines():
        if mt := re.match(r"===== (\d\d):(\d\d):(\d\d) ", line):
            out.append(datetime(2026, 12, 8, *map(int, mt.groups()), tzinfo=UTC))
    return out


def fig_serving_night() -> None:
    a, b = datetime(2026, 12, 8, 14, 10, tzinfo=UTC), datetime(2026, 12, 8, 18, 40, tzinfo=UTC)
    t = telemetry("ja-sql-gpu-cu13", a, b)
    first = t["sm_active_pct"][0][0]; last = t["sm_active_pct"][-1][0]
    work_start = min(step_times(LOGS / "pipeline.log")).timestamp()
    work_end = max(step_times(LOGS / "bench.log")).timestamp()
    h = lambda ts: (ts - first) / 3600  # noqa: E731  hours since the VM's first sample
    idle_h = h(last) - h(work_end)
    fig = plt.figure(figsize=(16, 9))
    header(fig, f"The serving VM's night: {(work_end - work_start) / 60:.0f} minutes of work, then "
                f"{idle_h:.0f} idle hours",
           "ja-sql-gpu-cu13 (Nebius, NVIDIA H200), Dec 8-9. A watcher missed the end of the job, so the VM ran empty "
           f"until stopped by hand: about ${idle_h * GPU_USD_PER_HOUR:.0f}.",
           "NVIDIA DCGM counters every ~20 s from Nebius monitoring; phases from the pipeline logs (results/logs). "
           "Setup: drivers, Python environments, the 65 GB model download, vLLM start.\n"
           "Fix: the watcher now fails loudly, checks its own credentials, and stops the VM through the API. "
           "Data: selfhosted/figures/gpu_serving_night.csv")
    top = fig.add_axes([0.06, 0.45, 0.86, 0.3]); bottom = fig.add_axes([0.06, 0.16, 0.86, 0.19])
    phases = [(h(first), h(work_start), WASH, 1.0, f"Setup ({(work_start - first) / 60:.0f} min)"),
              (h(work_start), h(work_end), BLUE, 0.10, f"Pipeline ({(work_end - work_start) / 60:.0f} min)"),
              (h(work_end), h(last), SERIOUS, 0.14, f"⚠ Idle, VM still billing: {idle_h:.1f} h, "
                                                    f"GPU empty at ~80 W (about ${idle_h * GPU_USD_PER_HOUR:.0f})")]
    for ax in (top, bottom):
        ax.set_xlim(0, h(last) + 0.05)
        for x0, x1, color, alpha, _ in phases:
            ax.axvspan(x0, x1, color=color, alpha=alpha, zorder=0, linewidth=0)
    for x0, x1, _, _, label in phases:  # inside each band, above the 100% line
        top.text(x0 + 0.03, 107, label, ha="left", va="center", fontsize=12, color=INK)
    top.set_ylim(0, 114); top.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    xs, ys = zip(*[(h(ts), v) for ts, v in t["sm_active_pct"]])
    top.plot(xs, ys, color=BLUE, linewidth=2 * PX * 1.4, solid_joinstyle="round", zorder=3)
    top.text(0, 1.05, "SMs active", transform=top.transAxes, fontsize=13, weight="bold")
    top.tick_params(labelbottom=False)
    xs, ys = zip(*[(h(ts), v) for ts, v in t["mem_used_gib"]])
    bottom.plot(xs, ys, color=BLUE, linewidth=2 * PX * 1.4, solid_joinstyle="round", zorder=3)
    bottom.set_ylim(0, 150); bottom.set_yticks([0, 50, 100, 150], ["0", "50", "100", "150 GiB"])
    bottom.text(0, 1.06, "GPU memory in use (gpt-oss-120b and the Qwen3-4B student served together)",
                transform=bottom.transAxes, fontsize=13, weight="bold")
    bottom.set_xlabel("hours since the VM started", fontsize=12, color=INK2)
    phase_of = lambda ts: "setup" if ts < work_start else "pipeline" if ts <= work_end else "idle"  # noqa: E731
    rows = [{"hours": round(h(ts), 4), "time_utc": datetime.fromtimestamp(ts, UTC).isoformat(), "phase": phase_of(ts),
             "sm_active_pct": v, "mem_used_gib": dict(t["mem_used_gib"]).get(ts),
             "power_w": dict(t.get("power_w", [])).get(ts)} for ts, v in t["sm_active_pct"]]
    save(fig, "gpu_serving_night", rows)


def save(fig, name: str, rows: list[dict]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    with (FIG / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"wrote selfhosted/figures/{name}.png and .csv")


def main() -> None:
    setup_style()
    runs = training_runs()
    fig_training_efficiency(runs)
    fig_training_timeline(runs)
    fig_serving_night()


if __name__ == "__main__":
    main()
