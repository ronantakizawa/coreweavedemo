"""Business case: the CFO's what-if page.

Move the business assumptions and see, from the logged evaluations in results/: each configuration's monthly saving
(repeated runs averaged, the confidence threshold re-chosen for the wrong-answer limit you set), the recommended
configuration, and whether serverless inference or dedicated GPUs is cheaper at that volume. Same math as the W&B
Report (ja_sql.business, ja_sql.serving), so the two always agree.

Run with the console: streamlit run app/console.py (this page appears in the sidebar).
"""
import json
import math
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _common import RESULTS, read_jsonl  # noqa: E402  (loads .env and puts src/ on the path)
from build_report import config_of, label, preset_of  # noqa: E402
from ja_sql.business import load_assumptions, summarize  # noqa: E402
from ja_sql.serving import HOURS_PER_MONTH, capacity_level, load_gpu_price  # noqa: E402

st.set_page_config(page_title="Business case", page_icon="💴", layout="wide")


@st.cache_data
def evaluations() -> dict[str, list[list[dict]]]:
    """configuration -> the records of each repeated run"""
    out: dict[str, list[list[dict]]] = {}
    for p in sorted(RESULTS.glob("*_t*.jsonl")):
        if re.search(r"_t\d+$", p.stem):
            out.setdefault(config_of(p.stem), []).append(read_jsonl(p))
    return out


@st.cache_data
def benchmarks() -> dict[str, dict]:
    return {json.loads(p.read_text())["setup"]["preset"]: json.loads(p.read_text())
            for p in sorted(RESULTS.glob("serving_*.json"))}


def yen(x: float) -> str:
    return f"¥{x:,.0f}" if x >= 0 else f"−¥{-x:,.0f}"


base = load_assumptions(ROOT / "business_assumptions.json")
st.title("💴 Business case: what is it worth, and how should we run it?")
st.caption("Every number comes from the logged evaluations (117 held-out factory questions, repeated runs). "
           "The starting assumptions are invented for the demo customer: replace them with the customer's.")

sb = st.sidebar
sb.header("Assumptions")
a = dict(base)
a["questions_per_month"] = sb.select_slider(
    "Questions per month", value=base["questions_per_month"],
    options=[100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000],
    format_func=lambda x: f"{x:,}")
a["analyst_minutes_per_question"] = sb.slider("Analyst minutes per question today", 5, 120,
                                              base["analyst_minutes_per_question"], step=5)
a["analyst_yen_per_hour"] = sb.slider("Analyst cost (¥ per hour)", 2_000, 20_000, base["analyst_yen_per_hour"], step=500)
a["cost_per_wrong_answer_yen"] = sb.select_slider(
    "Cost of one wrong number reaching a manager (¥)", options=[0, 10_000, 50_000, 100_000, 500_000, 1_000_000],
    value=base["cost_per_wrong_answer_yen"], format_func=lambda x: f"¥{x:,}")
a["max_wrong_rate"] = sb.select_slider("Wrong answers the customer accepts", options=[0.0, 0.005, 0.01, 0.02, 0.05],
                                       value=base["max_wrong_rate"], format_func=lambda x: f"{x:.1%}")

evals = evaluations()
if not evals:
    st.info("No evaluations in results/ yet: run scripts/run_eval.py first.")
    st.stop()

rows = []
for cfg, trials in evals.items():
    s = [summarize(recs, a) for recs in trials]
    avg = lambda f: sum(f(x) for x in s) / len(s)  # noqa: E731
    rows.append({"configuration": cfg, "Configuration": label(cfg), "Runs": len(s),
                 "Safe automation": avg(lambda x: x["chosen"]["automation_rate"]),
                 "Wrong": avg(lambda x: x["chosen"]["wrong_rate"]),
                 "Escalated": avg(lambda x: x["chosen"]["escalation_rate"]),
                 "AI cost a month": avg(lambda x: x["value"]["ai_cost_yen"] or 0),
                 "Monthly saving": avg(lambda x: x["value"]["monthly_saving_yen"]),
                 "Analyst hours saved": avg(lambda x: x["value"]["analyst_hours_saved"]),
                 "usd_per_question": avg(lambda x: x["usd_per_question"] or 0),
                 "Meets the limit": all(x["chosen"]["meets_target"] for x in s)})
rows.sort(key=lambda r: -r["Monthly saving"])
ok = [r for r in rows if r["Meets the limit"]]
best = ok[0] if ok else None

if best:
    st.subheader(f"Deploy: {best['Configuration']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Monthly saving after AI cost", yen(best["Monthly saving"]))
    c2.metric("Answered automatically and correctly", f"{best['Safe automation']:.1%}")
    c3.metric("Sent to an analyst", f"{best['Escalated']:.1%}")
    c4.metric("Analyst hours saved a month", f"{best['Analyst hours saved']:,.0f}")
else:
    st.warning(f"No configuration keeps wrong answers under {a['max_wrong_rate']:.1%}: every question goes to an analyst.")

st.dataframe(
    [{k: v for k, v in r.items() if k not in ("configuration", "usd_per_question")} for r in rows],
    hide_index=True, width="stretch",
    column_config={"Safe automation": st.column_config.NumberColumn(format="percent"),
                   "Wrong": st.column_config.NumberColumn(format="percent"),
                   "Escalated": st.column_config.NumberColumn(format="percent"),
                   "AI cost a month": st.column_config.NumberColumn(format="¥%,.0f"),
                   "Monthly saving": st.column_config.NumberColumn(format="¥%,.0f"),
                   "Analyst hours saved": st.column_config.NumberColumn(format="%,.0f")})
st.caption("A configuration that misses the limit escalates every question, so its saving is about zero or negative.")

st.subheader("Serverless inference or dedicated GPUs?")
bench = benchmarks()
lines = []
per_model = {}  # one row per served model: its best configuration (rows are sorted by saving)
for r in rows:
    per_model.setdefault(preset_of(r["configuration"]), r)
for preset, r in per_model.items():
    b = bench.get(preset)
    if not b:
        continue
    st_ = b["setup"]
    gpu_usd = load_gpu_price(ROOT / "gpu_prices.json", st_["gpu_platform"]) if st_.get("gpu_platform") \
        else st_["gpu_usd_per_hour"]
    cap = capacity_level(b["levels"], st_["slo_s"])
    tok_q = b["summary"].get("tokens_per_question")
    if not cap or not tok_q:
        continue
    monthly_tokens = tok_q * a["questions_per_month"]
    gpus = max(1, math.ceil(monthly_tokens / (cap["total_tokens_per_s"] * 3600 * HOURS_PER_MONTH)))
    dedicated = gpus * gpu_usd * HOURS_PER_MONTH
    serverless = r["usd_per_question"] * a["questions_per_month"]
    lines.append({"Configuration": r["Configuration"], "Tokens a month": f"{monthly_tokens / 1e6:,.1f} M",
                  "Serverless ($ a month)": round(serverless, 2), "GPUs needed": gpus,
                  "Dedicated GPUs ($ a month)": round(dedicated), "Cheaper": "serverless" if serverless <= dedicated
                  else "dedicated GPUs"})
if lines:
    st.dataframe(lines, hide_index=True, width="stretch")
    st.caption(f"Dedicated GPUs: one {bench[next(iter(bench))]['setup'].get('gpu') or 'GPU'} per "
               f"{HOURS_PER_MONTH} hours at the on-demand price in gpu_prices.json, sized for the average load at the "
               "measured capacity (p95 latency per model call under the benchmark's limit); peaks need more. "
               "Serverless: the evaluation's measured cost per question at W&B Inference prices.")
else:
    st.info("No serving benchmark in results/ yet: run scripts/bench_serving.py.")
