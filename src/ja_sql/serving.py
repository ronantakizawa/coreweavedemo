"""Self-hosted serving cost from measured throughput, against serverless per-token prices.

selfhosted/bench_serving.py measures throughput and latency per concurrency level; this module turns one benchmark into
money, so the benchmark and the report use the same formulas:

  capacity             the highest-throughput level whose p95 request latency stays within the SLO, with no errors
  self-hosted $/1M     GPU $/hour / (tokens/s at capacity x 3600) x 1e6   (a GPU busy at capacity all the time)
  serverless $/1M      the catalogue [input, output] price, weighted by the benchmark's input/output token mix
  break-even           tokens/day above which a dedicated GPU costs less than serverless

A dedicated GPU costs the same per hour busy or idle, and serverless costs per token, so serverless wins at low volume
and a GPU wins only above the break-even (and only if the GPU can serve that volume at all). scripts/build_report.py
uses it for the report's serving section.
"""
import json
from pathlib import Path

HOURS_PER_MONTH = 730  # 365 x 24 / 12: an average month
SECONDS_PER_DAY = 86_400


def load_gpu_price(path: Path, platform: str) -> float:
    """USD per GPU-hour of a platform in a GPU price file (selfhosted/gpu_prices.json)."""
    prices = json.loads(path.read_text(encoding="utf-8"))
    if platform not in prices or platform.startswith("_"):  # keys starting with _ are notes, not platforms
        raise KeyError(f"{platform} not in {path.name}; known: {[k for k in prices if not k.startswith('_')]}")
    return float(prices[platform])


def capacity_level(levels: list[dict], slo_s: float) -> dict | None:
    """The level with the most throughput among those within the latency SLO and without errors."""
    within = [r for r in levels if r["e2e_p95_s"] <= slo_s and r["errors"] == 0]
    return max(within, key=lambda r: r["total_tokens_per_s"]) if within else None


def costs(levels: list[dict], slo_s: float, gpu_usd_per_hour: float, gpus: int = 1,
          price: list[float] | None = None, tokens_per_question: float | None = None,
          questions_per_month: int | None = None, usd_per_question: float | None = None) -> dict:
    """Capacity and cost per 1M tokens, self-hosted vs serverless, from a benchmark's levels.

    usd_per_question: the serverless cost per question measured in an evaluation (its real input/output mix); when
    given, the customer's monthly serverless cost uses it instead of tokens x the benchmark's blended price.

    levels: one dict per concurrency level tested (concurrency, total_tokens_per_s, output_tokens_per_s, e2e_p95_s,
    errors, input_share = the share of input tokens). price: the serverless [input, output] USD per 1M tokens.
    """
    out = {"slo_s": slo_s, "gpu_usd_per_hour": gpu_usd_per_hour, "gpus": gpus}
    cap = capacity_level(levels, slo_s)
    if cap is None:  # no level meets the SLO without errors: no capacity, so no costs
        return out
    gpu_h = gpu_usd_per_hour * gpus  # USD per hour for all the GPUs
    tps = cap["total_tokens_per_s"]  # input + output tokens per second at capacity
    out |= {"capacity_concurrency": cap["concurrency"],
            # capacity at the highest level tested is a lower bound: the server might take more
            "capacity_is_lower_bound": cap["concurrency"] == max(r["concurrency"] for r in levels),
            "capacity_total_tokens_per_s": tps, "capacity_output_tokens_per_s": cap["output_tokens_per_s"],
            "capacity_e2e_p95_s": cap["e2e_p95_s"], "capacity_tokens_per_day": tps * SECONDS_PER_DAY,
            "input_share": cap["input_share"],
            "selfhosted_usd_per_m_tokens_at_capacity": gpu_h / (tps * 3600) * 1e6,
            "dedicated_gpu_usd_per_month": gpu_h * HOURS_PER_MONTH}
    if price:
        # the serverless price per 1M tokens for the benchmark's input/output mix
        blended = price[0] * cap["input_share"] + price[1] * (1 - cap["input_share"])
        breakeven = gpu_h * 24 / (blended / 1e6)  # the GPU's daily cost / the serverless price per token
        out |= {"serverless_usd_per_m_tokens_same_mix": blended, "breakeven_tokens_per_day": breakeven,
                # above the GPU's own capacity, one GPU can never be cheaper than serverless
                "breakeven_within_capacity": breakeven <= out["capacity_tokens_per_day"]}
        if tokens_per_question and questions_per_month:
            monthly = tokens_per_question * questions_per_month
            out |= {"tokens_per_question": tokens_per_question, "customer_monthly_tokens": monthly,
                    "usd_per_question": usd_per_question,
                    "customer_monthly_usd_serverless": (usd_per_question * questions_per_month
                                                        if usd_per_question is not None else monthly * blended / 1e6),
                    "customer_monthly_usd_dedicated_gpu": out["dedicated_gpu_usd_per_month"],
                    # tokens/day -> questions/day -> questions/month (730 / 24 days)
                    "breakeven_questions_per_month": breakeven / tokens_per_question * HOURS_PER_MONTH / 24}
    return out
