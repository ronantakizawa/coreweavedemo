"""Local LoRA SFT on your own GPU with TRL, logged to W&B with system metrics and MFU.

Why this exists next to the serverless runs: Serverless Training manages the GPUs, so it doesn't
expose GPU system metrics. This run shows what you instrument when you own the hardware, and it
gives a third point for the experiment comparison.

Lessons carried over from earlier labs:
  - Track MFU (model FLOPs utilization) and tokens/s per GPU, not only GPU utilization. In the
    Soperator lab, turning gradient checkpointing off was 10.6% faster and used 24% less energy per
    token, yet "utilization" dropped from 80% to 77%. Utilization is a health check; MFU and
    tokens per GPU-hour are what you optimize.
  - Check trainable-parameter dtypes on the first step (PEFT kept LoRA adapters in fp32 on a bf16
    base, costing 11.6% of GPU time in casts).
  - Validate during training and keep the best checkpoint (a second epoch overfit before).
  - Change one variable per run (here: --lora-r or --grad-ckpt).

MFU formula (LoRA, frozen base): model FLOPs per token ~= 4N + 8 * layers * hidden * seq_len.
  2N forward + 2N backward through activations (no weight gradients for the frozen base);
  the attention term is 2/3 of the usual training term 12 * L * d * T for the same reason.
  Recomputation from gradient checkpointing is NOT counted (that would be HFU, hardware FLOPs).

Usage (one GPU):
  python scripts/train_sft_local.py --lora-r 8
  python scripts/train_sft_local.py --lora-r 32
  python scripts/train_sft_local.py --lora-r 8 --no-grad-ckpt
Multi-GPU: accelerate launch --num_processes 2 scripts/train_sft_local.py --lora-r 8
"""
import argparse
import os
import time
from pathlib import Path

import torch
import wandb
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer

from _common import DATA, ENTITY, PROJECT, read_jsonl
from make_data import gold_trajectory

# Dense BF16 tensor-core peak per GPU (TFLOPS), from NVIDIA datasheets. Override with --peak-tflops.
PEAK_TFLOPS = {"H100 80GB HBM3": 989.5, "H100": 989.5, "H200": 989.5, "A100": 312.0, "L40S": 362.0,
               "L4": 121.0, "A10": 125.0}


def peak_for(name: str) -> float | None:
    for k, v in PEAK_TFLOPS.items():
        if k in name:
            return v
    return None


class MFUCallback(TrainerCallback):
    """Logs tokens/s per GPU and MFU at every logging step."""

    def __init__(self, flops_per_token_fn, peak_tflops: float | None, world_size: int):
        self.f, self.peak, self.ws = flops_per_token_fn, peak_tflops, world_size
        self.t, self.tok = None, 0

    def on_log(self, args, state, control, logs=None, **kw):
        now, seen = time.perf_counter(), state.num_input_tokens_seen
        if self.t is not None and seen > self.tok:
            tps_gpu = (seen - self.tok) / (now - self.t) / self.ws
            logs["perf/tokens_per_s_per_gpu"] = tps_gpu
            if self.peak:
                logs["perf/mfu"] = tps_gpu * self.f() / (self.peak * 1e12)
            if torch.cuda.is_available():
                logs["perf/max_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
        self.t, self.tok = now, seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="sft-gold:latest")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--peak-tflops", type=float)
    args = ap.parse_args()

    name = f"local-{args.model.split('/')[-1]}-r{args.lora_r}{'-nockpt' if args.no_grad_ckpt else ''}"
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="train", name=name, config=vars(args))
    art_dir = run.use_artifact(args.data).download()
    train_rows = read_jsonl(next(Path(art_dir).glob("*.jsonl")))
    val_rows = [gold_trajectory(r) for r in read_jsonl(DATA / "logistics_val.jsonl")]
    def as_ds(rows):
        return Dataset.from_list([{"messages": r["messages"], "tools": r["tools"]} for r in rows])

    cfg = AutoConfig.from_pretrained(args.model)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    peak = args.peak_tflops or peak_for(gpu)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    run.config.update({"gpu": gpu, "peak_tflops": peak, "world_size": world})

    trainer = SFTTrainer(
        model=args.model,
        train_dataset=as_ds(train_rows),
        eval_dataset=as_ds(val_rows),
        peft_config=LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=f"runs/{name}", num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=args.batch, gradient_accumulation_steps=1, bf16=True,
            gradient_checkpointing=not args.no_grad_ckpt, max_length=args.max_len,
            lr_scheduler_type="cosine", warmup_ratio=0.1, logging_steps=5,
            eval_strategy="steps", eval_steps=20, save_strategy="steps", save_steps=20,
            load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            save_total_limit=2, include_num_input_tokens_seen=True, report_to="wandb", run_name=name),
    )
    model = trainer.model
    n_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)
    trainable = {str(p.dtype) for p in model.parameters() if p.requires_grad}
    run.config.update({"base_params": n_params, "trainable_dtypes": sorted(trainable),
                       "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    print("trainable parameter dtypes:", trainable)  # expect a deliberate choice, not a silent fp32 default

    lens = [len(trainer.processing_class.apply_chat_template(r["messages"], tools=r["tools"], tokenize=True))
            for r in train_rows[:64]]
    seq = sum(lens) / len(lens)
    run.config.update({"mean_seq_len": seq})
    flops_per_token = lambda: 4 * n_params + 8 * cfg.num_hidden_layers * cfg.hidden_size * seq  # noqa: E731
    trainer.add_callback(MFUCallback(flops_per_token, peak, world))

    trainer.train()
    trainer.save_model(f"runs/{name}/best")
    adapter = wandb.Artifact(f"adapter-{name}", type="model",
                             metadata={"base_model": args.model, "lora_r": args.lora_r,
                                       "best_eval_loss": trainer.state.best_metric,
                                       "best_checkpoint": trainer.state.best_model_checkpoint})
    adapter.add_dir(f"runs/{name}/best")
    run.log_artifact(adapter, aliases=["best"])
    run.finish()


if __name__ == "__main__":
    main()
