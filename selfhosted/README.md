# selfhosted/: the code for our own GPU VM

Everything that ran on, or managed, the GPU VM we rented for this project: one H200 (141 GB) at Nebius, on demand at
$5.40 an hour (`gpu_prices.json`). It served the models for the evaluations, translated BIRD into Japanese, and ran
the earlier own-GPU training rounds. Training of the reported model ran on CoreWeave Serverless SFT instead
(`scripts/train_sft_serverless.py`).

The Python tools these scripts call stay in `scripts/` (`run_eval.py`, `train_sft_local.py`, `bench_serving.py`,
`translate_questions.py`, `build_mix.py`, ...). Every script here finds the repo root from its own location, and its
results land in `results/` and in W&B like everything else.

| File | Runs on | What it does |
|---|---|---|
| `watch_vm.sh` | Mac | Waits for a job's done-marker in the VM's logs, copies `results/` back, stops the VM through the Nebius API, then forwards the GPU telemetry (`export_gpu_telemetry.py`) |
| `demo.sh` | Mac | The live demo: `up` starts the VM, copies the repo, starts the models (`demo_up.sh`), starts the watcher and opens the SSH tunnel; `down` stops the models, and the watcher stops the VM |
| `demo_up.sh` | VM | The demo backend: gpt-oss-120b on :8001, Qwen3-4B with its adapters on :8002 |
| `serve_vllm.sh` | VM | gpt-oss-120b and the 4B student with its LoRA, for the self-hosted pipelines |
| `serve_qwen38.sh` | VM | Qwen3.8-27B and its Serverless-SFT LoRA, for the report's evaluations |
| `eval_qwen38_vm.sh` | VM | The report's evaluations of the 27B: factory test, probe, unseen databases, lenient re-scoring |
| `pipeline_selfhosted.sh` | VM | Evaluations, distillation data, traffic, cascade and serving benchmark (with `serve_vllm.sh`) |
| `pipeline_s2.sh` | VM | v2: the training-data fix, then evaluations |
| `pipeline_translate.sh` | VM | Translation-model bake-off, then all of BIRD into Japanese |
| `pipeline_v3.sh`, `pipeline_v3_rerun.sh`, `pipeline_v31.sh` | VM | v3: real-data mix, training, evaluations; a re-run of one v3 evaluation; v3.1: the targeted fix |
| `analyze_v3.sh`, `analyze_v31.sh` | Mac (no GPU) | The analyses after v3 and v3.1: paired tests, cascades, gates, logged to W&B |
| `export_gpu_telemetry.py` | Mac | The VM's GPU counters (DCGM, from Nebius monitoring) and VM logs to W&B: run `gpu-telemetry-nebius`, Artifacts `nebius-gpu-telemetry` and `vm-logs` |
| `make_gpu_figures.py` | Mac | GPU-utilization and MFU figures (`docs/figures/`) from that telemetry |
| `requirements-local-gpu.txt` | VM | Own-GPU training env (`scripts/train_sft_local.py`) |
| `requirements-serve.txt` | VM | vLLM env, in its own venv (vLLM pins its own torch) |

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
