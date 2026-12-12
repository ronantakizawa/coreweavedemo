"""Distillation data: run a large "teacher" model on the training questions, keep only the runs
whose SQL is verified correct by execution, and save them as SFT data for a cheap "student".

This is rejection sampling: the teacher's mistakes never reach the student. The teacher runs with
the glossary prompt; the saved examples use the plain system prompt, so the student learns the
business-calendar rules instead of needing them in every prompt (shorter prompts, lower cost).

Output: data/sft_distill_<teacher>.jsonl and a dataset artifact "sft-distill-<teacher>" whose
lineage points to logistics-train.

Input: data/logistics_train.jsonl (make_data.py), training questions on the logistics database only, so the
factory test stays unseen. train_sft_serverless.py --data sft-distill-<teacher>:latest trains on the output.

Usage: python scripts/build_distill.py --teacher deepseek-v4.1-flash
"""
import argparse
import asyncio

import wandb
import weave

from _common import DATA, ENTITY, PROJECT, WEAVE_PROJECT, read_jsonl, require_entity, write_jsonl
from ja_sql.agent import SYSTEM, TOOLS, make_client, run_episode
from ja_sql.models import presets
from ja_sql.scorers import execution_accuracy


def to_messages(transcript: list) -> list[dict]:
    """ART transcript (dicts + Choice objects) -> plain chat messages in OpenAI format."""
    msgs = []
    for m in transcript:
        if isinstance(m, dict):
            msgs.append({k: m[k] for k in ("role", "content", "tool_call_id", "tool_calls") if k in m})
            continue
        # an assistant Choice: keep its text and tool calls, in the plain OpenAI format of the other SFT files
        d = m.message.model_dump(exclude_none=True)
        out = {"role": "assistant", "content": d.get("content")}
        if d.get("tool_calls"):
            out["tool_calls"] = [{"id": tc["id"], "type": "function",
                                  "function": {"name": tc["function"]["name"],
                                               "arguments": tc["function"]["arguments"]}}
                                 for tc in d["tool_calls"]]
        msgs.append(out)
    msgs[0] = {"role": "system", "content": SYSTEM}  # drop the glossary: the student learns it
    return msgs


async def main() -> None:
    """Run the teacher on every training question, keep a verified run per question, write and log the data."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--samples", type=int, default=2, help="attempts per question (more = higher yield)")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    require_entity()
    weave.init(WEAVE_PROJECT)
    cfg = presets()[args.teacher]
    client = make_client(cfg["base_url"], cfg.get("api_key_env", "WANDB_API_KEY"),
                         WEAVE_PROJECT if "wandb.ai" in cfg["base_url"] else None)
    rows = read_jsonl(DATA / "logistics_train.jsonl")
    sem = asyncio.Semaphore(args.concurrency)  # questions at once; one question's attempts run one after another

    @weave.op(name="teacher_episode")
    async def teacher_episode(question: str, db: str, attempt: int) -> tuple[dict, list]:
        """One teacher attempt; a Weave op so its model and tool calls nest under one trace."""
        # temperature 0.7: a second attempt can succeed where the first failed
        return await run_episode(client, cfg["model_name"], question, db, glossary=True, temperature=0.7)

    async def one(r):
        """The first attempt whose SQL returns the gold result, as a training example; None if no attempt does."""
        async with sem:
            for attempt in range(args.samples):
                try:
                    res, tr = await teacher_episode(r["question"], r["db"], attempt)
                except Exception:  # noqa: BLE001
                    continue  # an API error costs this attempt, not the question
                if execution_accuracy(res, r["gold_sql"], r["ordered"], r["db"], r["category"])["correct"]:
                    return {"messages": to_messages(tr), "tools": TOOLS}
            return None

    kept = [x for x in await asyncio.gather(*(one(r) for r in rows)) if x]  # questions with no verified run drop out
    out = DATA / f"sft_distill_{args.teacher}.jsonl"
    write_jsonl(out, kept)
    print(f"kept {len(kept)}/{len(rows)} verified teacher trajectories -> {out.name}")

    run = wandb.init(entity=ENTITY, project=PROJECT, job_type="distill-data",
                     config={"teacher": cfg["model_name"], "samples": args.samples})
    run.use_artifact("logistics-train:latest")  # lineage: the questions came from logistics-train
    # yield: the share of questions with a verified teacher run
    art = wandb.Artifact(f"sft-distill-{args.teacher}", type="dataset",
                         metadata={"teacher": cfg["model_name"], "rows": len(kept), "questions": len(rows),
                                   "yield": len(kept) / len(rows)})
    art.add_file(str(out))
    run.log_artifact(art)
    run.finish()


if __name__ == "__main__":
    asyncio.run(main())
