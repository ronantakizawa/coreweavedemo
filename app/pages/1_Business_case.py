"""Business case: the CFO's what-if page.

Move the business assumptions and see, from the factory-test evaluations on W&B Inference in results/ (the ones the
W&B Report shows): each configuration's accuracy, the questions handed to an analyst, the wrong answers sent and the
monthly saving (repeated runs averaged), and the configuration that saves the most. Same math as the W&B Report
(ja_sql.business), so the two always agree.

How it works: Streamlit runs the page again on every slider move. For each configuration and each of its runs,
summarize() applies the answer rule (the agent answers when all 3 samples agree, or a majority if you pick it) and
prices the result with the sidebar's assumptions; the table shows the mean over the runs.

Run with the console: make demo (this page appears in the sidebar).
(Streamlit lists each file in app/pages/ in the sidebar; the 1_ prefix sets the order.) Needs the evaluation results
in results/, which git doesn't hold: `make results` downloads them (from W&B, or the GitHub release).
"""
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _common import RESULTS, read_jsonl  # noqa: E402  (loads .env and puts src/ on the path)
from ja_sql.business import load_assumptions, summarize  # noqa: E402

st.set_page_config(page_title="Business case", page_icon="💴", layout="wide")
# The configurations the report shows on the factory test, by results-file name (<configuration>_t<run>), with the
# report's names for them; result files of other configurations or test sets are left out
NAMES = {"gpt-oss-120b-glossary-n3": "gpt-oss-120b + glossary", "gpt-oss-120b-n3": "gpt-oss-120b, no glossary",
         "sft-qwen38-27b-glossary-n3": "fine-tuned 27B + glossary", "qwen3.8-27b-glossary-n3": "27B, not fine-tuned, + glossary",
         "qwen3.8-27b-think-glossary-n3": "27B, not fine-tuned, thinking on, + glossary"}


@st.cache_data
def evaluations() -> dict[str, list[list[dict]]]:
    """configuration -> the records of each repeated run: the factory test (117 questions) on W&B Inference, as in the
    report. Only the report's configurations (NAMES) count, so every configuration is judged on the same questions: a
    file of another test set has the set in its name (...-n3-spider_dev_ja_t0) and isn't one of them. Cached
    (st.cache_data): the files are read once, not on every slider move."""
    out: dict[str, list[list[dict]]] = {}
    for p in sorted(RESULTS.glob("*_t*.jsonl")):
        m = re.fullmatch(r"(.+)_t\d+", p.stem)  # <configuration>_t<run>
        if m and m.group(1) in NAMES:
            out.setdefault(m.group(1), []).append(read_jsonl(p))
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
# the agent's answer rule, as in the console: 1.0 = all 3 samples agree (the report's rule), 0.6 = 2 of 3
threshold = 1.0 if sb.radio("Answer when", ["all samples agree", "a majority agrees"]) == "all samples agree" else 0.6

evals = evaluations()
if not evals:
    st.info("No evaluations in results/ yet: run scripts/run_eval.py first.")
    st.stop()  # ends this run of the page here

# One table row per configuration: each run scored with the current assumptions and answer rule, then averaged over
# the runs
rows = []
for cfg, trials in evals.items():
    s = [summarize(recs, a, threshold) for recs in trials]
    avg = lambda f: sum(f(x) for x in s) / len(s)  # noqa: E731  (the mean of one measure over the runs)
    # Accuracy: correct answers among all questions. Sent to an analyst and Wrong answers sent: shares of all questions
    rows.append({"configuration": cfg, "Configuration": NAMES[cfg], "Runs": len(s),
                 "Accuracy": avg(lambda x: x["outcome"]["accuracy"]),
                 "Sent to an analyst": avg(lambda x: x["outcome"]["escalation_rate"]),
                 "Wrong answers sent": avg(lambda x: x["outcome"]["wrong_rate"]),
                 "AI cost a month": avg(lambda x: x["value"]["ai_cost_yen"] or 0),  # None (no price) counts as 0
                 "Monthly saving": avg(lambda x: x["value"]["monthly_saving_yen"]),
                 "Analyst hours saved": avg(lambda x: x["value"]["analyst_hours_saved"])})
# Highest saving first: the first is the recommendation
rows.sort(key=lambda r: -r["Monthly saving"])
best = rows[0]

st.subheader(f"Deploy: {best['Configuration']}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Monthly saving after AI cost", yen(best["Monthly saving"]))
c2.metric("Accuracy", f"{best['Accuracy']:.1%}")
c3.metric("Sent to an analyst", f"{best['Sent to an analyst']:.1%}")
c4.metric("Analyst hours saved a month", f"{best['Analyst hours saved']:,.0f}")

# Every configuration, without the raw configuration name; column_config shows shares as percentages and yen amounts
# with separators
st.dataframe(
    [{k: v for k, v in r.items() if k != "configuration"} for r in rows],
    hide_index=True, width="stretch",
    column_config={"Accuracy": st.column_config.NumberColumn(format="percent"),
                   "Sent to an analyst": st.column_config.NumberColumn(format="percent"),
                   "Wrong answers sent": st.column_config.NumberColumn(format="percent"),
                   "AI cost a month": st.column_config.NumberColumn(format="¥%,.0f"),
                   "Monthly saving": st.column_config.NumberColumn(format="¥%,.0f"),
                   "Analyst hours saved": st.column_config.NumberColumn(format="%,.0f")})
st.caption("Every question sent to an analyst costs analyst time as today, and every wrong answer sent costs the "
           "wrong-answer cost: a stricter answer rule trades one for the other.")
