# selfhosted/: the code for our own GPU VM

Everything that ran on, or managed, the GPU VM rented for the earlier rounds of this project: one H200 (141 GB) at
Nebius, on demand at $5.40 an hour (`gpu_prices.json`). It served the models for the first run of the evaluations,
translated BIRD into Japanese, benchmarked serving, and trained the 4B students. The reported model was trained on
CoreWeave Serverless SFT (`scripts/train_sft_serverless.py`), and every evaluation in the W&B Report ran on W&B
Inference (`scripts/pipeline_coreweave.sh`); nothing in this folder is needed to reproduce the report.

Every script here finds the repo root from its own location and imports the shared helpers from `scripts/`
(`_common.py`, `make_data.py`, `run_eval.py`, `build_mix.py`, ...); its results land in `results/` and in W&B like
everything else.

| File | Runs on | What it does |
|---|---|---|
| `watch_vm.sh` | Mac | Waits for a job's done-marker in the VM's logs, copies `results/` back, stops the VM through the Nebius API, then forwards the GPU telemetry (`export_gpu_telemetry.py`) |
| `demo.sh` | Mac | The live demo on the VM (before the W&B Inference credits): `up` starts the VM, copies the repo, starts the models (`demo_up.sh`), starts the watcher and opens the SSH tunnel; `down` stops the models, and the watcher stops the VM |
| `demo_up.sh` | VM | The demo backend: gpt-oss-120b on :8001, Qwen3-4B with its adapters on :8002 |
| `serve_vllm.sh` | VM | gpt-oss-120b and the 4B student with its LoRA, for the self-hosted pipelines |
| `serve_qwen38.sh` | VM | Qwen3.8-27B and its Serverless-SFT LoRA, for the first run of the report's evaluations |
| `eval_qwen38_vm.sh` | VM | That first run: factory test, probe, unseen databases, lenient re-scoring (the `vllm-*` results) |
| `pipeline_selfhosted.sh` | VM | Evaluations, distillation data, traffic, cascade and serving benchmark (with `serve_vllm.sh`) |
| `pipeline_s2.sh` | VM | v2: the training-data fix, then evaluations |
| `pipeline_translate.sh` | VM | Translation-model bake-off, then all of BIRD into Japanese |
| `pipeline_v3.sh`, `pipeline_v3_rerun.sh`, `pipeline_v31.sh` | VM | v3: real-data mix, training, evaluations; a re-run of one v3 evaluation; v3.1: the targeted fix |
| `analyze_v3.sh`, `analyze_v31.sh` | Mac (no GPU) | The analyses after v3 and v3.1: paired tests, cascades, gates, logged to W&B |
| `train_sft_local.py` | VM | Own-GPU LoRA training of the 4B students, with system metrics and MFU |
| `bench_serving.py` | Mac, against a vLLM server | Serving benchmark: throughput, latency and capacity at an SLO; self-hosted vs serverless $ per 1M tokens |
| `translate_questions.py` | Mac and VM | BIRD into Japanese: prepare the items (Mac), translate them through a vLLM server (VM), upload; its checks are tested offline (`tests/test_translate.py`) |
| `export_gpu_telemetry.py` | Mac | The VM's GPU counters (DCGM, from Nebius monitoring) and VM logs to W&B: run `gpu-telemetry-nebius`, Artifacts `nebius-gpu-telemetry` and `vm-logs` |
| `make_gpu_figures.py` | Mac | GPU-utilization, MFU and serving-night charts (`figures/`, each with a CSV of its numbers) from that telemetry |
| `gpu_prices.json` | – | The GPU-hour price `bench_serving.py` and `scripts/build_report.py` use |
| `requirements-local-gpu.txt` | VM | Own-GPU training env (`train_sft_local.py`) |
| `requirements-serve.txt` | VM | vLLM env, in its own venv (vLLM pins its own torch) |

## The GPU provider: Nebius

- **Tenant:** GPU work ran only in the tenant `coreweavedemo-6bw` (project `default-project-eu-north1`). The
  `csa-hiring-sandbox` tenant is never used. A VM was first created in the wrong tenant, then moved.
- **Price:** NVIDIA H200 NVLink, on demand, $5.40 per GPU-hour without VAT (eu-north1), from nebius.com/prices and
  docs.nebius.com/compute/resources/pricing, checked 2026-12-09 (`gpu_prices.json`).
- **Spend:** about 17 H200-hours (~$92) over the project, measured from the GPU telemetry: translating BIRD, serving
  the models for the evaluations, earlier experiments and idle time. That includes one 3-hour idle VM (~$16) after the
  watcher missed a job's end; the watcher was rewritten.
- **The CLI login lasts 12 hours.** Log in (any `nebius` command) before starting a watched job, so the login outlasts
  the watcher's cap; the watcher refuses to start otherwise.
- **Stop a VM only through the API:** `nebius compute instance stop --id <instance-id>`, then
  `nebius compute instance get --id <instance-id> --format json` shows `STOPPED`. A shutdown inside the guest doesn't
  stop billing. The last VMs: `ja-sql-gpu-cu13` (serving, pipelines, translation; `computeinstance-e00nde8vnrs7sawsy8`)
  and `ja-sql-gpu-dev` (training), both stopped.
- **GPU telemetry:** NVIDIA DCGM counters for both VMs, every ~20 s, from Nebius's metrics API (Prometheus; the CLI
  login token works), copied to W&B by `export_gpu_telemetry.py`: run
  [`gpu-telemetry-nebius`](https://forge.coreweave.com/wandb/ronantakizawa-demo/ja-text2sql/runs/nebius-gpu-telemetry);
  each training run carries its own averages under `nebius/*`, next to its MFU. Charts in `figures/`.
- **The demo on the VM:** `demo.sh up` (12.5 minutes in the 2026-12-09 test; $5.40 an hour while the VM runs) starts
  the VM and the models, smoke-tests one question, starts the watcher (it stops the VM when the demo ends, or after 4
  hours) and prints the console command; `demo.sh down` afterwards. The demo now runs on W&B Inference instead
  (`make demo`, no VM).

## Run on your own GPU

Everything still logs to W&B and Weave; only the model serving and training run on your machine.

```bash
# Fine-tuning env (one GPU): the versions the logged runs used
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install -r selfhosted/requirements-local-gpu.txt
python selfhosted/train_sft_local.py --show-example                                   # check the rendered format
python selfhosted/train_sft_local.py --lora-r 8 --no-grad-ckpt --max-steps 3 --eval-steps 3   # smoke test (most memory)
for s in 0 1 2; do python selfhosted/train_sft_local.py --lora-r 8 --seed $s; python selfhosted/train_sft_local.py --lora-r 32 --seed $s; done
python selfhosted/train_sft_local.py --lora-r 8 --no-grad-ckpt --seed 0              # MFU with checkpointing off

# Serving env (its own venv: vLLM pins its own torch; needs NVIDIA driver >= 580)
uv venv -p 3.12 ~/vllm/.venv && VIRTUAL_ENV=~/vllm/.venv uv pip install -r selfhosted/requirements-serve.txt --torch-backend=auto
wandb artifact get <entity>/ja-text2sql/adapter-<best run name>:best --root adapters/best   # the student adapter
ADAPTER_DIR=adapters/best VLLM=~/vllm/.venv/bin/vllm selfhosted/serve_vllm.sh         # gpt-oss-120b :8001, Qwen3-4B + LoRA :8002
PY=.venv/bin/python selfhosted/pipeline_selfhosted.sh   # smoke-gated: evaluations, distillation data, traffic, reports, Report

# Serving benchmark (each model alone on the GPU): throughput, latency, capacity at an SLO, self-hosted vs serverless
# $ per 1M tokens -> W&B run serving-bench-<preset> and results/serving_<preset>.json
python selfhosted/bench_serving.py --preset vllm-gpt-oss-120b
#    the fine-tuned 4B alone: vllm serve Qwen/Qwen3-4B-Instruct-2507 --gpu-memory-utilization 0.85 --enable-lora
#    --max-lora-rank 8 --lora-modules qwen3-4b-sft-v3-1=<adapter> (plus the flags in pipeline_v31.sh), then
python selfhosted/bench_serving.py --preset vllm-qwen3-4b-sft-v3-1 --levels 1,8,32,64,128,256,512,1024

# Later rounds (each logs its runs, datasets and adapters to W&B; each fetches what it needs when missing)
bash selfhosted/pipeline_s2.sh       # v2: the training-data fix (make_sft_v2.py), then evaluations
bash selfhosted/pipeline_v3.sh       # v3: Spider + BIRD + calendar mix, training, 13 evaluations (~2 h, 33 GB of BIRD databases)
bash selfhosted/pipeline_v31.sh      # v3.1: the measure-vs-phrasing fix (make_measure_examples.py), training, evaluations

# Analysis on any machine with the results (no GPU); lenient scoring and gates need the test databases in $V3DB
V3DB=~/v3db selfhosted/analyze_v3.sh
V3DB=~/v3db selfhosted/analyze_v31.sh
python scripts/build_report.py
```

Overrides: `PY`, `TRAIN_PY`, `VLLM` (the three environments), `SRC` (v3 inputs), `V3DB` (test databases). The
`vllm-*` presets in `src/ja_sql/models.py` point at these servers (override with `VLLM_LARGE_URL`, `VLLM_SMALL_URL`).

| Pipeline | What it does | GPU time on an H200 | Cost at $5.40/h | Downloads |
|---|---|---|---|---|
| `selfhosted/train_sft_local.py` (v1 grid, 9 runs) | LoRA rank 8 vs 32 x 3 seeds, checkpointing on/off | ~2 min a run | < $2 | Qwen3-4B (8 GB) |
| `selfhosted/pipeline_selfhosted.sh` | evaluations, distillation data, traffic, cascade, serving benchmark | ~2 h | ~$11 | + gpt-oss-120b (65 GB) |
| `selfhosted/pipeline_s2.sh` | v2: the training-data fix, then evaluations | ~20 min | ~$2 | – |
| `selfhosted/pipeline_translate.sh` | translation-model bake-off, then all of BIRD into Japanese | ~30 min | ~$3 | translation models (46 GB) |
| `selfhosted/pipeline_v3.sh` | v3: databases, real-data mix, training, 13 evaluations | ~2 h (34 min of training) | ~$11 | Spider 0.2 GB, BIRD 33 GB |
| `selfhosted/pipeline_v31.sh` | v3.1: targeted fix, training, evaluations | ~1 h | ~$6 | – |

Each pipeline is a shell script for a fresh Linux GPU machine. It fetches its inputs when they're missing
(`scripts/fetch_inputs.py`; adapters from W&B) and logs every run and result to W&B.

**Requirements:**
- **Software:** `requirements-local-gpu.txt` for training (PyTorch 2.11 for CUDA 12.8, Transformers, PEFT);
  `requirements-serve.txt` for vLLM 0.34 (NVIDIA driver >= 580).
- **Training:** v3's settings (batch 4, 3,072 tokens, no gradient checkpointing) peak at 110 GB, so they need an H200.
  On an 80 GB GPU use `--batch 2 --grad-accum 2` (about 75 GB) or leave gradient checkpointing on. v1 and v2 peak at
  20–62 GB.
- **Serving:** gpt-oss-120b (~65 GB) and the 4B student share one H200; alternatively use two GPUs.
- **Disk:** about 150 GB (models and BIRD databases).

## Running a job unattended

1. Start the VM, then copy the repo to it:
   `rsync -az --exclude .venv --exclude 'results*' --exclude runs --exclude wandb --exclude __pycache__ --exclude .env --exclude presets.local.json --exclude artifacts ./ demo@<ip>:~/ja/repo/`
2. Start the job in the background on the VM:
   `ssh demo@<ip> 'nohup bash ~/ja/repo/selfhosted/pipeline_v3.sh > ~/v3.log 2>&1 < /dev/null &'`
3. Watch it from the Mac:
   `selfhosted/watch_vm.sh demo@<ip> <instance-id> 'V3_DONE' 5 '~/v3.log'`. Here `5` is a cap in whole hours, after
   which the watcher stops the VM anyway.

Stop the VM only through the Nebius API (the watcher does). A shutdown from inside the guest doesn't stop billing. The
watcher needs the Nebius CLI logged in for longer than its cap, and the Mac must stay awake until the VM is stopped.
