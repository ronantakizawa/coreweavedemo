"""Live console for the Japanese analytics assistant: ask a question, watch the agent work, see the decision.

For each question the viewer sees:
  - the agent's tool calls (list_tables -> get_schema -> run_sql), the final SQL and its result table
  - confidence: how many of the n sampled runs returned the same result
  - the 年度 guardrail: the period the question names vs the date range the SQL covers, and its verdict
  - the decision: answered automatically, or 担当者に確認します (handed to an analyst), with the reason
  - ground truth for questions built from the menus (correct or wrong, and the failure type)
  - cost and latency, a link to the exact Weave trace, and 👍/👎 written onto that trace as feedback

Each question is also a turn in a Weave conversation (agent "ja-sql-analyst"), so it shows in the Agents view
and the Agent Lens tags (likely-wrong, escalated) can score it.

Every model runs on W&B Inference, as in the W&B Report: by default the fine-tuned Qwen3.8-27B (its LoRA served by
its W&B artifact name, thinking off as in the evaluations), with gpt-oss-120b as the large model of the cascade and the
agreement gate. Needs WANDB_API_KEY in .env and W&B Inference credits; a question costs about $0.008 with the 27B and
$0.0008 with gpt-oss-120b (3 samples).

Run:  make demo   (= streamlit run app/console.py; opens http://localhost:8501)
      (models are the W&B Inference presets in src/ja_sql/models.py; defaults via CONSOLE_MODEL, CONSOLE_STUDENT,
       CONSOLE_LARGE; CONSOLE_NO_WEAVE=1 skips Weave, for offline tests)
"""
import asyncio
import os
import sys
import time
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _common import WEAVE_PROJECT  # noqa: E402  (loads .env and puts src/ on the path)

import weave  # noqa: E402
from weave.conversation import Message  # noqa: E402

import ja_sql.agent as A  # noqa: E402
from ja_sql.calendar_guard import calendar_check  # noqa: E402
from ja_sql.models import WANDB_INFERENCE, load_prices, presets, price_for  # noqa: E402
from ja_sql.questions import enumerate_questions  # noqa: E402
from ja_sql.scorers import execution_accuracy  # noqa: E402
from ja_sql.sqlcheck import run_sql  # noqa: E402

AGENT = "ja-sql-analyst"
DB = "factory"
SITES = {"東京第一工場": "Tokyo No.1", "名古屋工場": "Nagoya", "大阪工場": "Osaka", "福岡工場": "Fukuoka", "仙台工場": "Sendai"}
CATS = {"電子部品": "electronic parts", "樹脂部品": "resin parts", "金属部品": "metal parts"}
METRICS = {"qty": "production volume (生産数)", "bad": "defects (不良数)"}
QUARTERS = {1: "Q1 (Apr–Jun)", 2: "Q2 (Jul–Sep)", 3: "Q3 (Oct–Dec)", 4: "Q4 (Jan–Mar of the next year)"}
HALVES = {"上期": "first half (Apr–Sep)", "下期": "second half (Oct–Mar)"}
REASONS = {"low_confidence": "the sampled answers disagreed, so confidence is too low",
           "calendar_guard": "the SQL's date range doesn't match the period the question names (年度 guardrail)"}
# The report's models, first in the menus: the fine-tuned 27B, gpt-oss-120b, the same 27B untrained
FEATURED = ["sft-qwen38-27b", "gpt-oss-120b", "qwen3.8-27b"]
TYPES = ["Fiscal year (年度), by plant", "Fiscal year (年度), one product category", "Half year (上期 / 下期), defects",
         "Quarter (四半期), downtime by cause", "Defect rate (不良率)", "Top 3 products (上位3件)",
         "Calendar year (暦年), total", "Reiwa month (令和), production"]

st.set_page_config(page_title="Analytics assistant console", page_icon="📊", layout="wide")


@st.cache_resource
def weave_client():
    return None if os.environ.get("CONSOLE_NO_WEAVE") else weave.init(WEAVE_PROJECT)


@st.cache_data
def question_bank() -> dict[str, dict]:
    """Every templated factory question by key, with its gold SQL (same phrasing as the datasets)."""
    return {r["key"]: r for r in enumerate_questions(DB, seed=0)}


def fy_label(y: int) -> str:
    return f"FY{y} (Apr {y} – Mar {y + 1})"


def builder() -> tuple[str | None, str]:
    """Menus in English -> (question key, English meaning)."""
    kind = st.selectbox("Question type", TYPES)
    c1, c2, c3 = st.columns(3)
    if kind.startswith("Fiscal year (年度), by plant"):
        fy = c1.selectbox("Fiscal year", [2023, 2024, 2025], index=2, format_func=fy_label)
        m = c2.radio("Metric", list(METRICS), format_func=METRICS.get)
        return f"fiscal_year|{fy}|{m}|by_site", f"Total {METRICS[m]} per plant in {fy_label(fy)}"
    if kind.startswith("Fiscal year (年度), one"):
        fy = c1.selectbox("Fiscal year", [2023, 2024, 2025], index=2, format_func=fy_label)
        m = c2.radio("Metric", list(METRICS), format_func=METRICS.get)
        cat = c3.selectbox("Product category", list(CATS), format_func=lambda c: f"{c} ({CATS[c]})")
        return f"fiscal_year|{fy}|{m}|{cat}", f"Total {METRICS[m]} for {CATS[cat]} in {fy_label(fy)}"
    if kind.startswith("Half"):
        fy = c1.selectbox("Fiscal year", [2023, 2024, 2025], index=2, format_func=fy_label)
        half = c2.radio("Half", list(HALVES), format_func=lambda h: f"{h} {HALVES[h]}")
        site = c3.selectbox("Plant", list(SITES), format_func=lambda s: f"{s} ({SITES[s]})")
        return f"half_year|{fy}|{half}|{site}", f"Total defects at {SITES[site]}, {HALVES[half]} of {fy_label(fy)}"
    if kind.startswith("Quarter"):
        fy = c1.selectbox("Fiscal year", [2023, 2024, 2025], index=2, format_func=fy_label)
        q = c2.radio("Quarter", list(QUARTERS), format_func=QUARTERS.get)
        site = c3.selectbox("Plant", list(SITES), format_func=lambda s: f"{s} ({SITES[s]})")
        return f"quarter|{fy}|Q{q}|{site}", f"Equipment downtime by cause at {SITES[site]}, {QUARTERS[q]} of {fy_label(fy)}"
    if kind.startswith("Defect rate"):
        fy = c1.selectbox("Fiscal year", [2023, 2024, 2025], index=2, format_func=fy_label)
        site = c2.selectbox("Plant", list(SITES), format_func=lambda s: f"{s} ({SITES[s]})")
        return f"rate|{fy}|{site}", f"Defect rate (defects / production) at {SITES[site]} in {fy_label(fy)}"
    if kind.startswith("Top"):
        fy = c1.selectbox("Fiscal year", [2023, 2024, 2025], index=2, format_func=fy_label)
        m = c2.radio("Metric", list(METRICS), format_func=METRICS.get)
        return f"topk|{fy}|{m}", f"Top 3 products by {METRICS[m]} in {fy_label(fy)}"
    if kind.startswith("Calendar"):
        y = c1.selectbox("Calendar year", [2024, 2025], index=1, format_func=lambda y: f"{y} (Jan–Dec)")
        m = c2.radio("Metric", list(METRICS), format_func=METRICS.get)
        scope = c3.selectbox("Scope", ["all"] + list(SITES), format_func=lambda s: "All plants" if s == "all" else f"{s} ({SITES[s]})")
        where = "all plants" if scope == "all" else SITES[scope]
        return f"calendar_year|{y}|{m}|{scope}", f"Total {METRICS[m]} for {where} in calendar {y} (Jan–Dec)"
    n = c1.selectbox("Reiwa year", [5, 6, 7, 8], index=2, format_func=lambda n: f"令和{n}年 = {2018 + n}")
    valid = [mo for mo in range(1, 13) if f"reiwa|{n}|{mo}" in question_bank()]
    mo = c2.selectbox("Month", valid)
    return f"reiwa|{n}|{mo}", f"Total production in {2018 + n}-{mo:02d} (令和{n}年{mo}月)"


def model_args(cfg: dict) -> dict:
    """A preset as draft_answer's arguments. extra_body goes with it: the Qwen3.8 presets turn thinking off there, as
    in the evaluations (W&B Inference runs Qwen3.8 with thinking on unless told otherwise)."""
    return {"model_name": cfg["model_name"], "base_url": cfg["base_url"],
            "api_key_env": cfg.get("api_key_env", "WANDB_API_KEY"),
            "project": WEAVE_PROJECT if "wandb.ai" in cfg["base_url"] else None,
            "extra_body": cfg.get("extra_body")}


def menu(ps: dict[str, dict]) -> list[str]:
    """The models offered: the W&B Inference presets, the report's first (self-hosted and local presets need servers
    this demo doesn't start)."""
    served = [k for k, cfg in ps.items() if cfg.get("base_url") == WANDB_INFERENCE]
    return [k for k in FEATURED if k in served] + [k for k in served if k not in FEATURED]


async def ask(question: str, route: dict) -> tuple[dict, object]:
    """One turn of the console's Weave conversation. Returns (result, draft call or None for a cascade)."""
    call = None
    kw = {"threshold": route["threshold"], "guard": route["guard"], "n": route["n"], "glossary": route["glossary"],
          "agent_spans": True}
    with weave.start_conversation(agent_name=AGENT, conversation_id=st.session_state.conversation_id):
        with weave.start_turn(user_message=question, model=route["label"], agent_name=AGENT,
                              system_instructions=[A.SYSTEM]) as turn:
            try:
                if route.get("agreement"):
                    kw.pop("threshold")
                    result = await A.answer_agreement(*(cfg for _, cfg in route["tiers"]), question, DB,
                                                      large_threshold=route["threshold"], **kw)
                elif route["cascade"]:
                    result = await A.answer_cascade(route["tiers"], question, DB, **kw)
                else:
                    result, call = await A.guarded_answer(question, DB, **kw, **model_args(route["cfg"]))
                turn.set_attributes({"ja_sql.escalated": result["escalated"], "ja_sql.confidence": result["confidence"],
                                     "ja_sql.guard_verdict": result.get("guard_verdict", "n/a"),
                                     "ja_sql.escalation_reason": result.get("escalation_reason") or "none",
                                     "ja_sql.tier": result.get("tier", "single"), "ja_sql.source": "console"})
                turn.record(output_messages=[Message.assistant(result["answer"] or "(回答なし)")])
            except Exception as e:
                turn.record_error(e)
                raise
    return result, call


def trace_url(call) -> str | None:
    """The call's Weave URL; None offline (CONSOLE_NO_WEAVE), where calls have no ID."""
    try:
        return call.ui_url if call is not None and getattr(call, "id", None) else None
    except ValueError:
        return None


def cost_usd(result: dict) -> float | None:
    prices, total = load_prices(), 0.0
    for m, (i, o) in (result.get("usage_by_model") or {}).items():
        p = price_for(m, prices)
        if not p:
            return None
        total += (i * p[0] + o * p[1]) / 1e6
    return total


def render(entry: dict) -> None:
    r, q, gold = entry["result"], entry["question"], entry["gold"]
    n = entry["route"]["n"]
    agree = round(r.get("confidence", 0.0) * n)
    if r["escalated"]:
        st.warning(f"**Handed to an analyst** (担当者に確認します): {REASONS.get(r.get('escalation_reason'), 'no usable SQL')}.")
    else:
        st.success("**Answered automatically.**")

    check = calendar_check(q, r.get("sql"))
    m = st.columns(5)
    m[0].metric("Confidence", f"{agree}/{n} agree")
    m[1].metric("年度 guardrail", check["verdict"])
    m[2].metric("Latency", f"{entry['latency']:.1f} s")
    usd = entry["cost"]
    m[3].metric("Cost / question", "-" if usd is None else f"${usd:.4f}")
    if gold:
        m[4].metric("Ground truth", "✅ correct" if gold["correct"] else f"❌ {gold['failure_type']}")
    else:
        m[4].metric("Ground truth", "n/a (free text)")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**What a manager receives**")
        st.write(r["answer"] or "(回答なし)")
        if r["escalated"] and r.get("auto_answer"):
            with st.expander("What the model would have said (held back)"):
                st.write(r["auto_answer"])
        if r.get("sql"):
            st.markdown("**Final SQL**")
            st.code(r["sql"], language="sql")
            rows, cols, err = run_sql(A.db_path(DB), r["sql"])
            if not err and rows:
                st.dataframe([dict(zip(cols, row)) for row in rows[:20]], width="stretch")
    with right:
        st.markdown("**年度 guardrail**")
        exp, found = check.get("expected"), check.get("found")
        st.write(f"Question means: `{exp[0]} → {exp[1]}`" if exp else "Question names no period.")
        st.write(f"SQL covers: `{found[0]} → {found[1]}`" if found else "SQL has no readable date bounds.")
        st.caption(f"Verdict: {check['verdict']}" + (f" ({check['reason']})" if check.get("reason") else ""))
        if r.get("tier"):
            st.markdown(f"**Route taken:** {r['tier']}")
        with st.expander(f"Agent steps ({len(r.get('tool_log', []))} tool calls in the chosen sample)", expanded=True):
            for t in r.get("tool_log", []):
                flag = " ⚠️ error" if t["error"] else (" ♻️ recovered" if t["recovered"] else "")
                st.markdown(f"`{t['step']}` **{t['tool']}**{flag}")
                st.code(t["arguments"], language="json")
                st.caption(t["result"][:300])
        if gold:
            with st.expander("Ground truth SQL"):
                st.code(entry["gold_sql"], language="sql")
        if entry.get("trace_url"):
            st.link_button("Open this trace in Weave", entry["trace_url"])


def sidebar_route() -> dict:
    ps = presets()
    names = menu(ps)
    sb = st.sidebar
    sb.header("Route")
    who = sb.radio("Who answers?", ["One model", "Cascade: student → large → analyst",
                                    "Agreement gate: both models answer; automate when they agree"])
    cascade, agreement = who != "One model", who.startswith("Agreement")

    def pick(label, env, fallback):
        want = os.environ.get(env, fallback)
        return sb.selectbox(label, names, index=names.index(want) if want in names else 0)

    sb.header("Policy")
    n = sb.select_slider("Samples per question (confidence)", [1, 3, 5], value=3)
    threshold = 1.0 if sb.radio("Answer when", ["all samples agree", "a majority agrees"]) == "all samples agree" else 0.6
    guard = sb.selectbox("年度 guardrail", ["mismatch", "strict", "off"])
    glossary = sb.checkbox("Business-calendar glossary in the prompt", value=True)
    if cascade:
        student, large = pick("Student (answers first)", "CONSOLE_STUDENT", "sft-qwen38-27b"), \
            pick("Large model (fallback)", "CONSOLE_LARGE", "gpt-oss-120b")
        tiers = [("student", model_args(ps[student])), ("large", model_args(ps[large]))]
        label = f"{student} + {large} (agree)" if agreement else f"{student} → {large}"
        return {"cascade": True, "agreement": agreement, "tiers": tiers, "label": label, "n": n,
                "threshold": threshold, "guard": guard, "glossary": glossary}
    model = pick("Model", "CONSOLE_MODEL", "sft-qwen38-27b")
    return {"cascade": False, "cfg": ps[model], "label": model, "n": n, "threshold": threshold, "guard": guard,
            "glossary": glossary}


def main() -> None:
    st.title("📊 Plant analytics assistant")
    st.caption("Japanese business questions answered from the factory database: answered automatically when confident "
               "and the 年度 guardrail passes, otherwise handed to an analyst. Every question is traced in Weave.")
    weave_client()
    st.session_state.setdefault("conversation_id", f"console-{uuid.uuid4().hex[:8]}")
    st.session_state.setdefault("history", [])
    route = sidebar_route()

    bank = question_bank()
    key, meaning = builder()
    row = bank.get(key)
    question = st.text_area("Question (Japanese; edit it or type your own)", value=row["question"] if row else "",
                            key=f"q-{key}", height=70)
    st.caption(f"Means: {meaning}" if row and question == row["question"] else "Free-text question: no ground truth.")

    if st.button("Ask the assistant", type="primary", disabled=not question.strip()):
        t0 = time.monotonic()
        with st.spinner(f"{route['label']}: {route['n']} samples, tool calls, guardrail…"):
            try:
                result, call = asyncio.run(ask(question.strip(), route))
            except Exception as e:  # noqa: BLE001 - show the failure to the viewer instead of a stack trace
                st.error(f"The model call failed: {type(e).__name__}: {str(e)[:300]}")
                return
        gold = None
        if row and question.strip() == row["question"]:
            gold = execution_accuracy(result, row["gold_sql"], row["ordered"], DB, row["category"])
        entry = {"question": question.strip(), "result": result, "route": route, "gold": gold,
                 "gold_sql": row["gold_sql"] if row else None, "latency": time.monotonic() - t0,
                 "cost": cost_usd(result), "trace_url": trace_url(call), "call": call}
        st.session_state.history.insert(0, entry)

    if st.session_state.history:
        latest = st.session_state.history[0]
        st.divider()
        render(latest)
        call = latest.get("call")
        if call is not None and weave_client() is not None:
            f1, f2, _ = st.columns([1, 1, 6])
            for col, emoji in ((f1, "👍"), (f2, "👎")):
                if col.button(emoji, key=f"fb-{emoji}-{len(st.session_state.history)}"):
                    call.feedback.add_reaction(emoji)
                    st.toast(f"{emoji} saved on the trace in Weave")
        st.divider()
        st.subheader("This session")
        st.dataframe([{
            "question": e["question"][:40], "route": e["route"]["label"],
            "decision": "escalated" if e["result"]["escalated"] else "answered",
            "confidence": f"{round(e['result'].get('confidence', 0) * e['route']['n'])}/{e['route']['n']}",
            "guardrail": e["result"].get("guard_verdict", "n/a"),
            "ground truth": "-" if not e["gold"] else ("correct" if e["gold"]["correct"] else e["gold"]["failure_type"]),
            "latency_s": round(e["latency"], 1), "cost_usd": None if e["cost"] is None else round(e["cost"], 5),
        } for e in st.session_state.history], width="stretch")


main()
