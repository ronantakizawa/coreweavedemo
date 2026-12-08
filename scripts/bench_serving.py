"""Serving benchmark: throughput, latency and cost per million tokens for a self-hosted model, logged to W&B.

Replays agent-shaped requests against an OpenAI-compatible endpoint (vLLM): the agent's system prompt and tools,
plus a factory question's tool-calling transcript cut at a random point, asking for the next message. Requests
run closed-loop at increasing concurrency, after a warm-up (PITFALLS #3), with the model alone on the GPU (#12).

Per concurrency level: requests/s, output and total tokens/s, time to first token, time per output token,
end-to-end latency p50/p95, errors.
Capacity: the highest level whose p95 request latency stays within --slo-s with no errors.
Cost at capacity: self-hosted $ per 1M tokens = GPU $/hour / (tokens/s x 3600) x 1e6, against the W&B Inference
list price for the same input/output mix (prices.json), and the break-even volume per day above which a dedicated
GPU is cheaper. With an evaluation results file, also the customer's monthly cost both ways.

The GPU price is an assumption (--gpu-usd-per-hour): set it to your provider's on-demand rate.

Usage:
  python scripts/bench_serving.py --preset vllm-gpt-oss-120b --gpu-usd-per-hour 3.5
  python scripts/bench_serving.py --preset vllm-qwen3-4b-sft --price-as Qwen/Qwen3.6-35B-A3B
  python scripts/bench_serving.py --preset vllm-qwen3-4b-sft --levels 1 --requests 2 --no-log   # quick check
"""
import argparse
import asyncio
import random
import statistics
import time

from _common import DATA, ENTITY, PROJECT, RESULTS, ROOT, git_rev, read_jsonl
from ja_sql.agent import GLOSSARY, SYSTEM, TOOLS, make_client
from ja_sql.business import load_assumptions
from ja_sql.models import load_prices, presets, price_for
from make_data import gold_trajectory


def workload(n: int, seed: int = 0) -> list[list[dict]]:
    """Agent-shaped prompts: system prompt + glossary, the question, and the gold transcript up to a random
    assistant turn (so the model produces a tool call or the final answer, as in a real episode)."""
    rows = read_jsonl(DATA / "factory_eval.jsonl")
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        msgs = gold_trajectory(rng.choice(rows))["messages"]
        cut = rng.choice(range(2, len(msgs), 2))  # ends with the question or a tool result
        prompt = [dict(m) for m in msgs[:cut]]
        prompt[0] = {"role": "system", "content": SYSTEM + GLOSSARY}
        out.append(prompt)
    return out


async def one(client, model: str, messages: list[dict], max_tokens: int) -> dict:
    t0, ttft, usage = time.perf_counter(), None, None
    stream = await client.chat.completions.create(
        model=model, messages=messages, tools=TOOLS, temperature=0.7, max_completion_tokens=max_tokens,
        stream=True, stream_options={"include_usage": True})
    async for chunk in stream:
        if ttft is None and chunk.choices:
            d = chunk.choices[0].delta
            extra = d.model_extra or {}
            if d.content or d.tool_calls or extra.get("reasoning_content") or extra.get("reasoning"):
                ttft = time.perf_counter() - t0
        if chunk.usage:
            usage = chunk.usage
    e2e = time.perf_counter() - t0
    return {"ttft": ttft if ttft is not None else e2e, "e2e": e2e,
            "in": usage.prompt_tokens if usage else 0, "out": usage.completion_tokens if usage else 0}


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0


async def level(client, model: str, prompts: list, conc: int, n_req: int, max_tokens: int) -> dict:
    sem = asyncio.Semaphore(conc)

    async def go(m):
        async with sem:
            try:
                return await one(client, model, m, max_tokens)
            except Exception as e:  # noqa: BLE001 - an error is a measurement, not a crash
                return {"error": repr(e)[:200]}

    t0 = time.perf_counter()
    res = await asyncio.gather(*(go(prompts[i % len(prompts)]) for i in range(n_req)))
    wall = time.perf_counter() - t0
    ok = [r for r in res if "error" not in r]
    tin, tout = sum(r["in"] for r in ok), sum(r["out"] for r in ok)
    tpot = [(r["e2e"] - r["ttft"]) / max(r["out"] - 1, 1) for r in ok if r["out"] > 1]
    return {"concurrency": conc, "requests": n_req, "errors": n_req - len(ok), "wall_s": wall,
            "requests_per_s": len(ok) / wall, "output_tokens_per_s": tout / wall,
            "total_tokens_per_s": (tin + tout) / wall, "input_share": tin / max(tin + tout, 1),
            "mean_input_tokens": tin / max(len(ok), 1), "mean_output_tokens": tout / max(len(ok), 1),
            "ttft_p50_s": pct([r["ttft"] for r in ok], 0.5), "ttft_p95_s": pct([r["ttft"] for r in ok], 0.95),
            "tpot_median_ms": 1000 * statistics.median(tpot) if tpot else 0.0,
            "e2e_p50_s": pct([r["e2e"] for r in ok], 0.5), "e2e_p95_s": pct([r["e2e"] for r in ok], 0.95)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--levels", default="1,8,32,64,128", help="concurrency levels (closed loop)")
    ap.add_argument("--requests", type=int, help="requests per level (default: max(16, 3 x concurrency))")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--slo-s", type=float, default=8.0, help="p95 latency limit per model call (an agent answer "
                    "takes 3-5 calls, so 8 s per call is about a 30 s answer)")
    ap.add_argument("--gpu-usd-per-hour", type=float, default=3.5, help="ASSUMPTION: the GPU's on-demand price")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--price-as", help="price the served model as this catalogue model (e.g. a LoRA student)")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    cfg = presets()[args.preset]
    levels = [int(x) for x in args.levels.split(",")]
    prompts = workload(256)  # built before wandb.init, so gold_trajectory's tool calls aren't traced
    client = make_client(cfg["base_url"], cfg.get("api_key_env", "WANDB_API_KEY"))

    async def sweep():
        await level(client, cfg["model_name"], prompts, 8, 16, args.max_tokens)  # warm-up, not recorded
        out = []
        for c in levels:
            r = await level(client, cfg["model_name"], prompts, c, args.requests or max(16, 3 * c), args.max_tokens)
            print(f"conc {c:4d}: {r['total_tokens_per_s']:8.0f} tok/s total, {r['output_tokens_per_s']:7.0f} out, "
                  f"p95 {r['e2e_p95_s']:5.1f} s, TTFT p95 {r['ttft_p95_s']:4.2f} s, errors {r['errors']}")
            out.append(r)
        return out

    rows = asyncio.run(sweep())
    within = [r for r in rows if r["e2e_p95_s"] <= args.slo_s and r["errors"] == 0]
    cap = max(within, key=lambda r: r["total_tokens_per_s"]) if within else None
    price = price_for(args.price_as or cfg["model_name"], load_prices())
    summary = {"slo_s": args.slo_s, "gpu_usd_per_hour": args.gpu_usd_per_hour}
    if cap:
        gpu_h = args.gpu_usd_per_hour * args.gpus
        self_per_m = gpu_h / (cap["total_tokens_per_s"] * 3600) * 1e6
        summary |= {"capacity_concurrency": cap["concurrency"], "capacity_total_tokens_per_s": cap["total_tokens_per_s"],
                    "capacity_output_tokens_per_s": cap["output_tokens_per_s"],
                    "selfhosted_usd_per_m_tokens_at_capacity": self_per_m}
        if price:
            blended = price[0] * cap["input_share"] + price[1] * (1 - cap["input_share"])
            summary |= {"serverless_usd_per_m_tokens_same_mix": blended,
                        "breakeven_tokens_per_day": gpu_h * 24 / (blended / 1e6)}
            evals = sorted(RESULTS.glob(f"{args.preset}-n3_t0.jsonl")) + sorted(RESULTS.glob(f"{args.preset}-glossary-n3_t0.jsonl"))
            if evals:  # the customer's real volume: questions/month x tokens per question (3 samples included)
                recs = read_jsonl(evals[0])
                tok_q = sum(r["input_tokens"] + r["output_tokens"] for r in recs) / len(recs)
                q = load_assumptions(ROOT / "business_assumptions.json")["questions_per_month"]
                summary |= {"tokens_per_question": tok_q,
                            "customer_monthly_tokens": tok_q * q,
                            "customer_monthly_usd_serverless": tok_q * q * blended / 1e6,
                            "customer_monthly_usd_dedicated_gpu": gpu_h * 730}
    for k, v in summary.items():
        print(f"  {k}: {v:,.4f}" if isinstance(v, float) else f"  {k}: {v}")
    if args.no_log:
        return
    import json
    import subprocess
    import urllib.request

    import wandb

    def server_version() -> str | None:
        try:
            with urllib.request.urlopen(cfg["base_url"].rsplit("/v1", 1)[0] + "/version", timeout=5) as r:
                return json.load(r).get("version")
        except Exception:  # noqa: BLE001
            return None

    def gpu_name() -> str | None:
        try:
            return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                           text=True).splitlines()[0].strip()
        except Exception:  # noqa: BLE001
            return None

    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="serving-benchmark",
                     name=f"serving-bench-{args.preset}",
                     config={"preset": args.preset, "model": cfg["model_name"], "server_version": server_version(),
                             "gpu": gpu_name(), "gpus": args.gpus, "levels": levels, "max_tokens": args.max_tokens,
                             "slo_s": args.slo_s, "gpu_usd_per_hour_assumed": args.gpu_usd_per_hour,
                             "price_as": args.price_as or cfg["model_name"], "serverless_price_usd_per_m": price,
                             "workload": "agent-shaped: system+glossary, question, gold transcript cut at random",
                             "isolation": "model alone on the GPU", "git": git_rev()})
    table = wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])
    run.log({"levels": table,
             "throughput_vs_latency": wandb.plot.line(table, "e2e_p95_s", "total_tokens_per_s",
                                                      title="Total tokens/s vs p95 latency (one point per concurrency)")})
    run.summary.update(summary)
    run.finish()


if __name__ == "__main__":
    main()
