"""Business case: the CFO's what-if page.

Move the business assumptions and see, from the factory-test evaluations on W&B Inference in results/ (the ones the
W&B Report shows): each configuration's monthly saving (repeated runs averaged, the confidence threshold re-chosen for
the wrong-answer limit you set) and the recommended configuration. Same math as the W&B Report (ja_sql.business), so
the two always agree.

How it works: Streamlit runs the page again on every slider move. For each configuration and each of its runs,
summarize() picks the confidence threshold with the most safe automation under the wrong-answer limit and prices it
with the sidebar's assumptions; the table shows the mean over the runs. The recommendation is the configuration with
the highest mean saving among those that meet the limit in every run: the report's rule (build_report.best_group).

Run with the console: make demo (this page appears in the sidebar).
(Streamlit lists each file in app/pages/ in the sidebar; the 1_ prefix sets the order.) Needs the evaluation results
in results/, which git doesn't hold: make results downloads them from W&B.
"""
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _common import RESULTS, read_jsonl  # noqa: E402  (loads .env and puts src/ on the path)
from build_report import config_of, label, split_of  # noqa: E402  (the report's rules for result-file names)
from ja_sql.business import load_assumptions, summarize  # noqa: E402

st.set_page_config(page_title="Business case", page_icon="💴", layout="wide")
# The report's names for its configurations (report_figures.FT_RUNS and the rest); any other falls back to label()
NAMES = {"gpt-oss-120b-glossary-n3": "gpt-oss-120b + glossary", "gpt-oss-120b-n3": "gpt-oss-120b, no glossary",
         "sft-qwen38-27b-glossary-n3": "fine-tuned 27B + glossary", "qwen3.8-27b-glossary-n3": "27B, not fine-tuned, + glossary",
         "qwen3.8-27b-think-glossary-n3": "27B, not fine-tuned, thinking on, + glossary"}


@st.cache_data
def evaluations() -> dict[str, list[list[dict]]]:
    """configuration -> the records of each repeated run: the factory test (117 questions) on W&B Inference, as in the
    report. The other test sets (the probe, the unseen databases) and the earlier self-hosted runs (vllm-*) are left
    out, so every configuration is judged on the same questions. Cached (st.cache_data): the files are read once, not
    on every slider move."""
    out: dict[str, list[list[dict]]] = {}
    for p in sorted(RESULTS.glob("*_t*.jsonl")):
        # a run file (<configuration>_t<run>), on the factory test (no test-set suffix), not self-hosted
        if re.search(r"_t\d+$", p.stem) and split_of(p.stem) == "factory_eval" and not p.stem.startswith("vllm-"):
            out.setdefault(config_of(p.stem), []).append(read_jsonl(p))
    return out


def yen(x: float) -> str:
    """Yen, with a true minus sign for a negative saving (a configuration that escalates everything still pays for
    the AI)."""
    return f"¥{x:,.0f}" if x >= 0 else f"−¥{-x:,.0f}"


# The invented defaults (business_assumptions.json): the sliders start there
base = load_assumptions(ROOT / "business_assumptions.json")
st.title("💴 Business case: what is it worth, and how should we run it?")
st.caption("Every number comes from the evaluations on W&B Inference (117 held-out factory questions, repeated runs). "
           "The starting assumptions are invented for the demo customer: replace them with the customer's.")

sb = st.sidebar
sb.header("Assumptions")
# Each widget sets one assumption in a copy; yen_per_usd stays as in the file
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
    st.stop()  # ends this run of the page here

# One table row per configuration: each run scored with the current assumptions (guardrail on, summarize()'s
# default), then averaged over the runs
rows = []
for cfg, trials in evals.items():
    s = [summarize(recs, a) for recs in trials]
    avg = lambda f: sum(f(x) for x in s) / len(s)  # noqa: E731  (the mean of one measure over the runs)
    # Safe automation, Wrong, Escalated: shares of all questions (answered and right, answered and wrong, analyst)
    rows.append({"configuration": cfg, "Configuration": NAMES.get(cfg, label(cfg)), "Runs": len(s),
                 "Safe automation": avg(lambda x: x["chosen"]["automation_rate"]),
                 "Wrong": avg(lambda x: x["chosen"]["wrong_rate"]),
                 "Escalated": avg(lambda x: x["chosen"]["escalation_rate"]),
                 "AI cost a month": avg(lambda x: x["value"]["ai_cost_yen"] or 0),  # None (no price) counts as 0
                 "Monthly saving": avg(lambda x: x["value"]["monthly_saving_yen"]),
                 "Analyst hours saved": avg(lambda x: x["value"]["analyst_hours_saved"]),
                 # deployable only when every run stays under the limit
                 "Meets the limit": all(x["chosen"]["meets_target"] for x in s)})
# Highest saving first; the recommendation is the first that meets the limit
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

# Every configuration, without the raw configuration name; column_config shows shares as percentages and yen amounts
# with separators
st.dataframe(
    [{k: v for k, v in r.items() if k != "configuration"} for r in rows],
    hide_index=True, width="stretch",
    column_config={"Safe automation": st.column_config.NumberColumn(format="percent"),
                   "Wrong": st.column_config.NumberColumn(format="percent"),
                   "Escalated": st.column_config.NumberColumn(format="percent"),
                   "AI cost a month": st.column_config.NumberColumn(format="¥%,.0f"),
                   "Monthly saving": st.column_config.NumberColumn(format="¥%,.0f"),
                   "Analyst hours saved": st.column_config.NumberColumn(format="%,.0f")})
st.caption("A configuration that misses the limit escalates every question, so its saving is about zero or negative.")
