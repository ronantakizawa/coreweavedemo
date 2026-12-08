"""Fine-tune a cheap "student" model with Serverless SFT (OpenPipe ART on CoreWeave's managed GPUs).

Business goal: match a large model's safe automation rate at a fraction of the cost per answer.
The default student, Qwen3.6-35B-A3B, activates only 3B parameters per token. Note that Serverless
Training fixes its LoRA rank at 1; NVIDIA Nemotron 3.5 Lightning (also 3B active) uses rank 8 and is
the alternative if rank 1 can't learn enough (--base nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B).

Each run trains a LoRA adapter from a versioned dataset Artifact, so W&B records
which data produced which checkpoint. The trained adapter is served on Serverless Inference right
away, at wandb-artifact:///<entity>/<project>/<name>:step<N>, so the agent can be evaluated on it
with no serving setup.

Before training (step 0) and after it, the script runs the agent greedily on logistics_val and
logs execution accuracy as val/reward. Checkpoints are chosen on this validation score, never on
the factory eval set, which stays held out.

Lineage: the dataset Artifact is downloaded inside ART's own W&B run for this model, the same run
that logs the LoRA checkpoints, so the Artifacts graph reads dataset -> training run -> checkpoint.
The run config records the dataset version, hyperparameters and git revision.

Runs (one variable each, see PLAN.md §4):
  python scripts/train_sft_serverless.py --name ja-sql-smoke --data sft-gold:latest --max-steps 2  # platform check
  python scripts/train_sft_serverless.py --name ja-sql-s1 --data sft-gold:latest
  python scripts/train_sft_serverless.py --name ja-sql-s2 --data sft-distill-deepseek-v4.1-flash:latest
  python scripts/train_sft_serverless.py --name ja-sql-s3 --data sft-gold-plus-mined:latest
"""
import argparse
import asyncio
from pathlib import Path

import art
from art.serverless.backend import ServerlessBackend
from art.utils.sft import train_sft_from_file

from _common import DATA, ENTITY, PROJECT, git_rev, read_jsonl, require_entity
from ja_sql.agent import TOOLS, run_episode
from ja_sql.scorers import execution_accuracy

DEFAULT_BASE = "Qwen/Qwen3.6-35B-A3B"


def dataset_file(model: art.TrainableModel, artifact: str) -> str:
    """Download the dataset Artifact in ART's W&B run and return its one .jsonl file.

    ART 0.5.24's train_sft_from_file takes a local path, not an Artifact. Using the Artifact in the run
    that later logs the checkpoints records the lineage. _get_wandb_run is ART's own accessor for that
    run (private in 0.5.24; re-check it when upgrading ART).
    """
    run = model._get_wandb_run()
    if run is None:
        raise SystemExit("WANDB_API_KEY is not set; ART can't open its W&B run.")
    folder = Path(run.use_artifact(f"{ENTITY}/{PROJECT}/{artifact}").download())
    files = sorted(folder.glob("*.jsonl"))
    if len(files) != 1:
        raise SystemExit(f"{artifact} must contain exactly one .jsonl file, found {[f.name for f in files]}")
    return str(files[0])


async def validate(model: art.TrainableModel, rows: list[dict], concurrency: int = 8) -> float:
    """Greedy agent runs on the validation prompts; logs accuracy as val/reward at the current step."""
    client = model.openai_client()
    name = model.get_inference_name()
    sem = asyncio.Semaphore(concurrency)

    async def one(r):
        async with sem:
            result, transcript = await run_episode(client, name, r["question"], r["db"])
            ok = execution_accuracy(result, r["gold_sql"], r["ordered"], r["db"], r["category"])["correct"]
            return art.Trajectory(messages_and_choices=transcript, tools=TOOLS, reward=float(ok),
                                  metrics={"correct": float(ok), "steps": result["steps"],
                                           "truncated": result["truncated"]},
                                  metadata={"id": r["id"], "category": r["category"]}).finish()

    trajs = await asyncio.gather(*(one(r) for r in rows), return_exceptions=True)
    ok = [t for t in trajs if isinstance(t, art.Trajectory)]
    await model.log([art.TrajectoryGroup([t]) for t in ok], split="val", step=await model.get_step())
    acc = sum(t.reward for t in ok) / len(rows)
    print(f"step {await model.get_step()}: val accuracy {acc:.3f} ({len(ok)}/{len(rows)} completed)")
    return acc


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="model name; one name per configuration")
    ap.add_argument("--data", required=True, help="dataset artifact, e.g. sft-gold:latest")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--base", default=DEFAULT_BASE, help="student base model (Serverless Training catalogue)")
    ap.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke test)")
    args = ap.parse_args()
    require_entity()

    backend = ServerlessBackend()  # reads WANDB_API_KEY
    model = art.TrainableModel(name=args.name, run_name=args.name, project=PROJECT, entity=ENTITY,
                               base_model=args.base)
    model.update_wandb_config({"dataset": args.data, "base_model": args.base, "epochs": args.epochs,
                               "peak_lr": args.lr, "batch_size": args.batch_size, "schedule": "cosine",
                               "warmup_ratio": 0.1, "assistant_turns": "all", "max_steps": args.max_steps,
                               "val_set": "logistics_val", "git": git_rev()})
    await model.register(backend)
    val = read_jsonl(DATA / "logistics_val.jsonl")

    if await model.get_step() > 0:
        print(f"{args.name} is already trained (step {await model.get_step()}); validating only. "
              "Use a new --name for a new configuration.")
    else:
        train_file = dataset_file(model, args.data)
        await validate(model, val)  # step 0 = the base model, the reference for this run
        await train_sft_from_file(model=model, file_path=train_file, epochs=args.epochs,
                                  batch_size=args.batch_size, peak_lr=args.lr, schedule_type="cosine",
                                  warmup_ratio=0.1, assistant_turns="all", final_step=args.max_steps,
                                  verbose=True)
    await validate(model, val)
    step = await model.get_step()
    print("Evaluate this checkpoint on the held-out factory set:")
    print(f"  TRAINED_MODEL=wandb-artifact:///{ENTITY}/{PROJECT}/{args.name}:step{step} "
          f"python scripts/run_eval.py --models trained --trials 3")
    print("Then compare cost and automation: python scripts/business_report.py results/*_t0.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
