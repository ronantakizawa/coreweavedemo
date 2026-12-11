"""LoRA SFT on your own GPU, logged to W&B with system metrics and MFU.

Why this exists next to the serverless runs: Serverless Training manages the GPUs, so it doesn't
expose GPU system metrics. This run shows what you instrument when you own the hardware: W&B records
GPU utilization, memory, power and temperature, and this script adds tokens/s per GPU and MFU.

Rules from PITFALLS.md applied here:
  #1/#4  MFU, not GPU utilization, is the efficiency number; utilization is a health check. Formula below.
  #6     The untrained base model is the reference: validation loss is logged at step 0 before training.
  #8     One variable per run (--lora-r, --no-grad-ckpt, --seed); everything else is fixed and logged.
  #9     world_size and the global batch are logged, so a scaled run can be compared.
  #10    Smoke-test the highest-memory config with --max-steps before timed runs.
  #11    Repeat with --seed to see seed noise before claiming a difference.
  #15    Harness: tool-call arguments are rendered as JSON objects, exactly as the serving stack's
         template renders them (the OpenAI format stores them as JSON strings; rendering those
         would double-encode them). --show-example prints one rendered example to check by eye.
  #22    The checkpoint is chosen on validation loss (load_best_model_at_end), not the last step.
  #23    Trainable-parameter dtypes are logged. Deliberate choice: bf16 base, fp32 LoRA weights (PEFT's
         default) so small updates aren't rounded away; the cost is some casting overhead.
  #24/26 git revision and package versions in the config; the best adapter is a W&B Artifact.

Loss is computed on assistant turns only (tool calls and the final answer), not on the system prompt,
the question or tool results.

MFU (model FLOPs utilization), LoRA on a frozen base, per trained token:
    4 * N            forward (2N) + backward through activations (2N); frozen weights get no gradient
  + 6 * N_lora       the LoRA weights do get gradients
  + 12 * L * d * T   attention scores and values (QK^T, AV): no weights, so the backward pass costs the
                     full 2x forward even with a frozen base. T is the token-weighted mean sequence
                     length; causal masking is ignored, as in the PaLM convention.
  N counts matmul parameters (the input embedding lookup is not a matmul). Recomputation from gradient
  checkpointing is NOT counted: that would be HFU (hardware FLOPs utilization).
  Tokens are real tokens, not padding.

Usage (one GPU):
  python selfhosted/train_sft_local.py --show-example                      # check the rendered format
  python selfhosted/train_sft_local.py --lora-r 8 --no-grad-ckpt --max-steps 3   # smoke test (highest memory)
  python selfhosted/train_sft_local.py --lora-r 8 --seed 0
  python selfhosted/train_sft_local.py --lora-r 32 --seed 0
  python selfhosted/train_sft_local.py --lora-r 8 --no-grad-ckpt --seed 0
"""
import argparse
import importlib.metadata as md
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import wandb
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))  # the shared helpers stay in scripts/
from _common import DATA, ENTITY, PROJECT, git_rev, read_jsonl  # noqa: E402
from make_data import gold_trajectory  # noqa: E402

# Dense BF16 tensor-core peak per GPU (TFLOPS), from NVIDIA datasheets. Override with --peak-tflops.
PEAK_TFLOPS = {"H100": 989.5, "H200": 989.5, "B200": 2250.0, "A100": 312.0, "L40S": 362.0, "L4": 121.0, "A10": 125.0}
CLAIM = ("Turning gradient checkpointing off raises MFU and tokens/s at a memory cost, with the same validation "
         "loss (same math). Rank 32 does not beat rank 8 on validation loss by more than seed noise with 166 "
         "training conversations.")


def peak_for(name: str) -> float | None:
    return next((v for k, v in PEAK_TFLOPS.items() if k in name), None)


def template_messages(messages: list[dict]) -> list[dict]:
    """OpenAI-format messages -> what HF chat templates expect: tool-call arguments as objects, content as str."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": {
                "name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"] or "{}")}}
                for tc in m["tool_calls"]]
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def encode(tok, example: dict, max_len: int) -> dict:
    """Token ids for the whole conversation; labels only on assistant turns (-100 elsewhere).

    Assistant spans are found in the rendered text (prefix with the generation prompt -> end of the turn)
    and mapped to tokens with offsets, so tokenizer merges at span edges can't shift the mask.
    """
    msgs, tools = template_messages(example["messages"]), example.get("tools")
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            start = len(tok.apply_chat_template(msgs[:i], tools=tools, tokenize=False, add_generation_prompt=True))
            end = len(tok.apply_chat_template(msgs[:i + 1], tools=tools, tokenize=False))
            assert text[:end].startswith(text[:start]) and end > start, "template is not prefix-stable"
            spans.append((start, end))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    labels = [tid if any(s <= a < e for s, e in spans) else -100 for tid, (a, _) in zip(ids, enc["offset_mapping"])]
    return {"input_ids": ids[:max_len], "attention_mask": [1] * min(len(ids), max_len), "labels": labels[:max_len],
            "n_tokens": len(ids)}


class CountingTrainer(Trainer):
    """Counts the real (non-padding) tokens of each training step, for tokens/s and MFU.

    Counted in training_step, not in the collator: the collator also serves evaluation batches, which
    would inflate the count.
    """
    tokens = 0

    def training_step(self, model, inputs, *args, **kwargs):
        CountingTrainer.tokens += int(inputs["attention_mask"].sum())
        return super().training_step(model, inputs, *args, **kwargs)


class PerfCallback(TrainerCallback):
    """Logs tokens/s per GPU, MFU and peak memory at every logging step (x-axis: train/global_step)."""

    def __init__(self, flops_per_token: float, peak_tflops: float | None, world_size: int):
        self.f, self.peak, self.ws = flops_per_token, peak_tflops, world_size
        self.t, self.tok, self.mfu = None, 0, []

    def on_step_begin(self, args, state, control, **kw):
        if self.t is None:  # start the clock at the first step (excludes model load and step-0 eval)
            self.t, self.tok = time.perf_counter(), CountingTrainer.tokens

    def on_evaluate(self, args, state, control, **kw):
        self.t = None  # restart the window at the next step, so evaluation time isn't counted as training

    def on_log(self, args, state, control, logs=None, **kw):
        now, seen = time.perf_counter(), CountingTrainer.tokens
        if self.t is None or seen <= self.tok or "loss" not in (logs or {}):
            return
        tps = (seen - self.tok) / (now - self.t) / self.ws
        row = {"perf/tokens_per_s_per_gpu": tps, "train/global_step": state.global_step}
        if self.peak:
            row["perf/mfu"] = tps * self.f / (self.peak * 1e12)
            self.mfu.append(row["perf/mfu"])
        if torch.cuda.is_available():
            row["perf/max_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
        wandb.log(row)
        self.t, self.tok = now, seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="sft-gold:latest")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--eval-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="micro-batches per optimizer step (effective batch = batch x grad-accum): the same "
                         "training with less memory, e.g. --batch 2 --grad-accum 2 for long examples without checkpointing")
    ap.add_argument("--group-by-length", action="store_true",
                    help="batch examples of similar length (less padding; v3, whose lengths vary more)")
    ap.add_argument("--keep-last", action="store_true",
                    help="keep the final weights instead of the lowest-validation-loss checkpoint (the validation "
                         "set is the logistics domain only; on a mix of other data it would favour early checkpoints)")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after N optimizer steps")
    ap.add_argument("--peak-tflops", type=float)
    ap.add_argument("--show-example", action="store_true", help="print one rendered training example and exit")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.show_example:
        ex = gold_trajectory(read_jsonl(DATA / "logistics_val.jsonl")[0])
        e = encode(tok, ex, args.max_len)
        print(tok.decode(e["input_ids"]))
        print("\n--- trained-on tokens (assistant turns only) ---\n" +
              tok.decode([t for t, lab in zip(e["input_ids"], e["labels"]) if lab != -100]))
        return

    smoke = args.max_steps > 0
    # Build the validation conversations before wandb.init: wandb.init also starts Weave, and gold_trajectory
    # runs the (traced) tools, which would log build-time tool calls into the project's Traces.
    val_src = read_jsonl(DATA / "logistics_val.jsonl")
    val_rows = [gold_trajectory(r) for r in val_src]
    data_tag = args.data.split(":")[0].removeprefix("sft-gold").removeprefix("sft-").lstrip("-")  # "", "v2", "mix-v3"
    name = (f"{'smoke-' if smoke else ''}local-{args.model.split('/')[-1]}-r{args.lora_r}"
            f"{'-nockpt' if args.no_grad_ckpt else ''}{'-' + data_tag if data_tag else ''}-s{args.seed}")
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="train", name=name,
                     tags=["local-gpu"] + (["smoke"] if smoke else []),
                     config=vars(args) | {"git": git_rev(), "claim": CLAIM,
                                          "packages": {p: md.version(p) for p in
                                                       ("torch", "transformers", "peft", "wandb", "datasets")}})
    train_dir = Path(run.use_artifact(args.data).download())  # lineage: dataset -> this run -> adapter
    train_rows = read_jsonl(next(train_dir.glob("*.jsonl")))
    train_qs = {r["messages"][1]["content"] for r in train_rows}
    assert not train_qs & {r["question"] for r in val_src}, "validation question also in training data"
    if train_rows[0]["messages"][0].get("role") == "system":  # validate under the training system prompt
        for v in val_rows:  # (v3 trains with the glossary in it; sft-gold and v2 without, so no change there)
            v["messages"][0] = dict(train_rows[0]["messages"][0])

    train_enc = [encode(tok, r, args.max_len) for r in train_rows]
    dropped_long = sum(e["n_tokens"] > args.max_len for e in train_enc)
    train_enc = [e for e in train_enc if e["n_tokens"] <= args.max_len]  # a cut-off example teaches a cut-off answer
    val_enc = [encode(tok, r, args.max_len) for r in val_rows]
    lens = [e["n_tokens"] for e in train_enc]
    truncated = sum(e["n_tokens"] > args.max_len for e in val_enc)
    attn_t = sum(n * n for n in lens) / sum(lens)  # token-weighted mean length (attention cost grows with T^2)

    def as_ds(rows):
        return Dataset.from_list([{k: e[k] for k in ("input_ids", "attention_mask", "labels")} for e in rows])

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    cfg = model.config
    emb = model.get_input_embeddings().weight
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    n_matmul = sum(p.numel() for p in model.parameters()) - (0 if tied else emb.numel())
    if not args.no_grad_ckpt:
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    print("trainable parameter dtypes:", trainable_dtypes, "| LoRA params:", n_lora)
    flops_per_token = 4 * n_matmul + 6 * n_lora + 12 * cfg.num_hidden_layers * cfg.hidden_size * attn_t

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    peak = args.peak_tflops or peak_for(gpu)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    steps_per_epoch = math.ceil(len(train_enc) / (args.batch * args.grad_accum * world))
    total_steps = args.max_steps if smoke else math.ceil(steps_per_epoch * args.epochs)
    run.config.update({"gpu": gpu, "peak_tflops": peak, "world_size": world, "global_batch": args.batch * args.grad_accum * world,
                       "train_conversations": len(train_enc), "val_conversations": len(val_enc),
                       "truncated_examples": truncated, "dropped_long_examples": dropped_long,
                       "mean_seq_len": sum(lens) / len(lens),
                       "attn_weighted_seq_len": attn_t, "matmul_params": n_matmul, "lora_params": n_lora,
                       "trainable_dtypes": trainable_dtypes, "flops_per_token": flops_per_token,
                       "total_steps": total_steps}, allow_val_change=True)

    trainer = CountingTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"runs/{name}", num_train_epochs=args.epochs, max_steps=args.max_steps,
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=max(1, int(0.1 * total_steps)),
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum, bf16=True, gradient_checkpointing=not args.no_grad_ckpt,
            train_sampling_strategy="group_by_length" if args.group_by_length else "random",
            gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5,
            eval_strategy="steps", eval_steps=args.eval_steps, save_strategy="steps", save_steps=args.eval_steps,
            load_best_model_at_end=not args.keep_last, metric_for_best_model="eval_loss", greater_is_better=False,
            save_total_limit=2, seed=args.seed, data_seed=args.seed, report_to="wandb", run_name=name),
        train_dataset=as_ds(train_enc), eval_dataset=as_ds(val_enc),
        data_collator=DataCollatorForSeq2Seq(tokenizer=tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
    )
    perf = PerfCallback(flops_per_token, peak, world)
    trainer.add_callback(perf)

    base = trainer.evaluate()  # step 0: the untrained base model is the reference for this run
    run.summary["eval/base_loss"] = base["eval_loss"]
    t0 = time.perf_counter()
    out = trainer.train()
    best_dir = f"runs/{name}/{'final' if args.keep_last else 'best'}"
    trainer.save_model(best_dir)
    best = trainer.state.best_metric
    run.summary.update({"eval/best_loss": best, "eval/best_vs_base": best - base["eval_loss"] if best else None,
                        "best_checkpoint": trainer.state.best_model_checkpoint,
                        "eval/final_loss": next((h["eval_loss"] for h in reversed(trainer.state.log_history)
                                                 if "eval_loss" in h), None),
                        "adapter_weights": "final" if args.keep_last else "best",
                        "perf/mfu_mean": sum(perf.mfu) / len(perf.mfu) if perf.mfu else None,
                        "perf/mfu_median": sorted(perf.mfu)[len(perf.mfu) // 2] if perf.mfu else None,
                        "perf/train_wall_s": time.perf_counter() - t0, "train_loss_final": out.training_loss})
    if not smoke:
        adapter = wandb.Artifact(f"adapter-{name}", type="model",
                                 metadata={"base_model": args.model, "lora_r": args.lora_r, "seed": args.seed,
                                           "grad_ckpt": not args.no_grad_ckpt, "best_eval_loss": best,
                                           "base_eval_loss": base["eval_loss"],
                                           "best_checkpoint": trainer.state.best_model_checkpoint,
                                           "weights": "final" if args.keep_last else "best"})
        adapter.add_dir(best_dir)
        run.log_artifact(adapter, aliases=["final" if args.keep_last else "best"])
    run.finish()


if __name__ == "__main__":
    main()
