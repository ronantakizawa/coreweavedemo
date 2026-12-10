"""Forward the Nebius GPU telemetry to W&B on CoreWeave Forge.

Every Nebius VM runs a monitoring agent that records NVIDIA DCGM counters about every 20 s for as long as the VM runs
(training, serving, downloads, idle) and keeps them for a limited time; W&B only samples the GPU while a W&B run is
active. This script copies the Nebius record into the W&B project, next to the runs:

  1. the DCGM series of the project's VMs, read from the Nebius metrics API (Prometheus HTTP API, authenticated with
     the Nebius CLI login), saved as results/gpu_telemetry/nebius_dcgm.csv (all history, long format);
  2. the W&B run `gpu-telemetry-nebius` (one run, resumed on each export; only new samples are appended) with every
     counter charted against time, per VM;
  3. the Artifacts `nebius-gpu-telemetry` (that CSV) and `vm-logs` (results/logs: the VM-side pipeline, benchmark and
     vLLM logs);
  4. each training run's averages over the window its MFU was measured in (tensor-core, SM and memory-bandwidth
     activity, power, peak memory), in its summary under `nebius/`, so MFU can be set against the hardware counters
     in W&B. (Evaluation and benchmark runs are created after their GPU work; the timeline covers them.)

Usage: python selfhosted/export_gpu_telemetry.py [--until 2026-12-09T01:00] [--dry-run]
Needs the Nebius CLI logged in (any nebius command opens the login). The token is never printed or stored.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))  # the shared helpers stay in scripts/
from _common import ENTITY, PROJECT, RESULTS, git_rev  # noqa: E402

NEBIUS = os.environ.get("NEBIUS", str(Path.home() / ".nebius/bin/nebius"))
NEBIUS_PROJECT = os.environ.get("NEBIUS_PROJECT_ID", "project-e00dg7z4pr00t0z24mx2ms")  # coreweavedemo-6bw, eu-north1
API = f"https://read.monitoring.api.nebius.cloud/projects/{NEBIUS_PROJECT}/service-provider/prometheus/api/v1"
START = datetime(2026, 12, 8, tzinfo=timezone.utc)  # before the first GPU VM in this project (10:22 UTC)
RUN_ID, RUN_NAME = "nebius-gpu-telemetry", "gpu-telemetry-nebius"
OUT = RESULTS / "gpu_telemetry"
# DCGM field -> (key, scale). PROF counters are fractions of time (0-1), shown as %; frame buffer MiB -> GiB.
METRICS = {
    "DCGM_FI_DEV_GPU_UTIL": ("gpu_util_pct", 1),  # "GPU busy": any kernel running (what nvidia-smi shows)
    "DCGM_FI_PROF_SM_ACTIVE": ("sm_active_pct", 100),  # SMs with work assigned
    "DCGM_FI_PROF_SM_OCCUPANCY": ("sm_occupancy_pct", 100),  # resident warps vs the maximum
    "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE": ("tensor_active_pct", 100),  # tensor-core pipe busy: the hardware side of MFU
    "DCGM_FI_PROF_DRAM_ACTIVE": ("dram_active_pct", 100),  # memory bandwidth in use
    "DCGM_FI_DEV_FB_USED": ("mem_used_gib", 1 / 1024),
    "DCGM_FI_DEV_POWER_USAGE": ("power_w", 1),
    "DCGM_FI_DEV_SM_CLOCK": ("sm_clock_mhz", 1),
    "DCGM_FI_DEV_GPU_TEMP": ("temp_c", 1),
}
CHUNK = timedelta(hours=6)


def nebius_token() -> str:
    out = subprocess.run([NEBIUS, "--no-browser", "--auth-timeout", "30s", "iam", "get-access-token"],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if out.returncode or not out.stdout.strip():
        raise SystemExit("the Nebius CLI is not logged in: run any nebius command, finish the login, try again")
    return out.stdout.strip()


def vm_names() -> dict[str, str]:
    out = subprocess.run([NEBIUS, "--no-browser", "--auth-timeout", "30s", "compute", "instance", "list",
                          "--parent-id", NEBIUS_PROJECT, "--format", "json"], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL)
    items = json.loads(out.stdout or "{}").get("items", []) if out.returncode == 0 else []
    return {i["metadata"]["id"]: i["metadata"]["name"] for i in items}


def fetch(token: str, until: datetime) -> dict[str, dict[float, dict[str, float]]]:
    """instance_id -> unix time -> {key: value}, the raw samples (no resampling), START..until"""
    data: dict[str, dict[float, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    hdr = {"Authorization": f"Bearer {token}"}
    for field, (key, scale) in METRICS.items():
        a = START
        while a < until:
            b = min(a + CHUNK, until)
            r = requests.get(f"{API}/query", headers=hdr, timeout=120,
                             params={"query": f"{field}[{int((b - a).total_seconds())}s]", "time": b.timestamp()})
            r.raise_for_status()
            for s in r.json()["data"]["result"]:  # one series per VM and physical GPU (a restart can change the GPU)
                inst = s["metric"].get("instance_id", "?")
                for t, v in s["values"]:
                    row = data[inst][float(t)]
                    row[key] = max(row.get(key, float("-inf")), float(v) * scale)
            a = b
    return data


def window_stats(samples: dict[float, dict[str, float]], a: float, b: float) -> dict | None:
    rows = [v for t, v in samples.items() if a <= t <= b]
    if len(rows) < 2:  # too short to say anything (one sample every ~20 s)
        return None
    out: dict = {"samples": len(rows)}
    for key, _ in METRICS.values():
        vals = [r[key] for r in rows if key in r]
        if vals and key == "mem_used_gib":
            out["mem_used_gib_max"] = round(max(vals), 3)
        elif vals:
            out[f"{key}_mean"] = round(sum(vals) / len(vals), 3)
    return out


def run_window(run) -> tuple[float, float] | None:
    """Training runs: the span their MFU was measured over. Other runs (evaluations, benchmarks) are created after the
    GPU work to log results (a few seconds long), so their own window says nothing about the GPU: skipped; the
    telemetry run's timeline covers them."""
    if not run.name.startswith(("local-", "smoke-")):
        return None
    ts = [h["_timestamp"] for h in run.scan_history(keys=["_timestamp", "perf/mfu"], page_size=1000)]
    return (min(ts), max(ts)) if ts else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", help="UTC, e.g. 2026-12-09T01:00 (default: 5 minutes ago, so late samples aren't missed)")
    ap.add_argument("--dry-run", action="store_true", help="fetch and summarize, write nothing")
    args = ap.parse_args()
    until = (datetime.fromisoformat(args.until).replace(tzinfo=timezone.utc) if args.until
             else datetime.now(timezone.utc) - timedelta(minutes=5))

    data = fetch(nebius_token(), until)
    names = vm_names()
    vm = lambda i: names.get(i, i)  # noqa: E731  (a deleted VM keeps its id)
    for inst, samples in sorted(data.items()):
        ts = sorted(samples)
        peak = {k: round(max(r.get(k, 0) for r in samples.values()), 1) for k, _ in METRICS.values()}
        print(f"{vm(inst)}: {len(ts)} samples, {datetime.fromtimestamp(ts[0], timezone.utc):%m-%d %H:%M} to "
              f"{datetime.fromtimestamp(ts[-1], timezone.utc):%m-%d %H:%M} UTC; peaks {peak}")

    api = wandb.Api(timeout=60)
    annotations = []
    for run in api.runs(f"{ENTITY}/{PROJECT}", per_page=200):
        if "sandbox-superseded" in run.tags or run.name == RUN_NAME or run.state == "running":
            continue  # sandbox runs ran in another tenant, whose telemetry isn't ours to read; a running run's
            # process rewrites its summary, so it is annotated by the next export
        w = run_window(run)
        if not w:
            continue
        best = max(((inst, window_stats(s, *w)) for inst, s in data.items()), key=lambda x: (x[1] or {}).get("samples", 0))
        if best[1]:
            annotations.append((run, {"nebius/vm": vm(best[0]), **{f"nebius/{k}": v for k, v in best[1].items()}}))
    print(f"{len(annotations)} GPU runs get their Nebius averages, e.g.:")
    for run, ann in annotations[:4]:
        print(f"  {run.name}: {ann}")
    if args.dry_run:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "nebius_dcgm.csv"
    with csv_path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["time_utc", "unix", "instance_id", "vm", "metric", "value"])
        for inst, samples in sorted(data.items()):
            for t in sorted(samples):
                for k, v in sorted(samples[t].items()):
                    wr.writerow([datetime.fromtimestamp(t, timezone.utc).isoformat(), t, inst, vm(inst), k, v])
    meta = {"source": f"Nebius metrics API (Prometheus), project {NEBIUS_PROJECT}, raw samples",
            "metrics": {k: f for f, (k, _) in METRICS.items()}, "from": START.isoformat(), "until": until.isoformat(),
            "vms": {i: vm(i) for i in data}, "samples": {vm(i): len(s) for i, s in data.items()}}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))

    run = wandb.init(entity=ENTITY or None, project=PROJECT, id=RUN_ID, name=RUN_NAME, job_type="telemetry",
                     resume="allow", config={"source": meta["source"], "git": git_rev()})
    last = float(run.summary.get("last_exported_unix", 0))
    wandb.define_metric("utc_hours_since_dec8")
    for inst in data:
        wandb.define_metric(f"{vm(inst)}/*", step_metric="utc_hours_since_dec8")
    rows = sorted((t, inst, vals) for inst, s in data.items() for t, vals in s.items() if t > last)
    for t, inst, vals in rows:
        wandb.log({"utc_hours_since_dec8": (t - START.timestamp()) / 3600, **{f"{vm(inst)}/{k}": v for k, v in vals.items()}})
    new_last = max([last] + [t for t, _, _ in rows])
    run.summary["last_exported_unix"] = new_last
    run.summary["last_exported_utc"] = datetime.fromtimestamp(new_last, timezone.utc).isoformat() if new_last else None

    art = wandb.Artifact("nebius-gpu-telemetry", type="telemetry", metadata=meta,
                         description="NVIDIA DCGM counters of the project's Nebius GPU VMs, ~20 s samples (long format)")
    art.add_file(str(csv_path)); art.add_file(str(OUT / "meta.json"))
    run.log_artifact(art)
    logs = RESULTS / "logs"
    if logs.exists():
        la = wandb.Artifact("vm-logs", type="logs", description="VM-side logs: pipelines, serving benchmark, vLLM servers",
                            metadata={"files": sorted(p.name for p in logs.iterdir())})
        la.add_dir(str(logs)); run.log_artifact(la)
    run.finish()
    print(f"logged {len(rows)} new samples to run {RUN_NAME}; artifacts nebius-gpu-telemetry, vm-logs")

    for r, ann in annotations:
        r.summary.update(ann)
    print(f"annotated {len(annotations)} runs with nebius/* averages")


if __name__ == "__main__":
    main()
