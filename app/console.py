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

Who answers (the sidebar's routes; each model samples n answers, and the 年度 guardrail checks the one it gives):
  One model       answers when enough of its samples agree and the guardrail passes; otherwise an analyst does
  Cascade         the student (default: the fine-tuned 27B) first; if it would escalate, the large model; if that
                  would too, an analyst (agent.answer_cascade)
  Agreement gate  both models answer at once. If their final queries return the same rows, the answer goes out;
                  else the large model answers alone if its own samples agree enough; else an analyst does
                  (agent.answer_agreement)

How the page works: Streamlit runs this whole file again on every click or menu change. What must survive a rerun is
kept in st.session_state (the Weave conversation ID, the answers so far); slow setup is cached (st.cache_resource,
st.cache_data). main() draws the page: sidebar_route() (route and policy), builder() (the question), ask() when the
button is clicked (one Weave turn), render() (the latest answer).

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

AGENT = "ja-sql-analyst"  # the agent's name in Weave's Agents view
DB = "factory"  # the synthetic factory database (data/factory.db), the one the factory test asks about
# Menu choices: the values the question keys use (Japanese names, metric codes, quarter numbers), with the English
# the menus show
SITES = {"東京第一工場": "Tokyo No.1", "名古屋工場": "Nagoya", "大阪工場": "Osaka", "福岡工場": "Fukuoka", "仙台工場": "Sendai"}
CATS = {"電子部品": "electronic parts", "樹脂部品": "resin parts", "金属部品": "metal parts"}
METRICS = {"qty": "production volume (生産数)", "bad": "defects (不良数)"}
QUARTERS = {1: "Q1 (Apr–Jun)", 2: "Q2 (Jul–Sep)", 3: "Q3 (Oct–Dec)", 4: "Q4 (Jan–Mar of the next year)"}
HALVES = {"上期": "first half (Apr–Sep)", "下期": "second half (Oct–Mar)"}
# The escalation reasons agent.decide() and the agreement gate set, in English for the "Handed to an analyst" banner
REASONS = {"low_confidence": "the sampled answers disagreed, so confidence is too low",
           "calendar_guard": "the SQL's date range doesn't match the period the question names (年度 guardrail)",
           "models_disagree": "the two models' queries returned different rows, and the large model wasn't sure"}
# The report's models, first in the menus: the fine-tuned 27B, gpt-oss-120b, the same 27B untrained
FEATURED = ["sft-qwen38-27b", "gpt-oss-120b", "qwen3.8-27b"]
# The question types of the first menu; builder() picks the branch by how the label starts
TYPES = ["Fiscal year (年度), by plant", "Fiscal year (年度), one product category", "Half year (上期 / 下期), defects",
         "Quarter (四半期), downtime by cause", "Defect rate (不良率)", "Top 3 products (上位3件)",
         "Calendar year (暦年), total", "Reiwa month (令和), production"]

# Browser tab title and icon; the wide layout uses the full window width
st.set_page_config(page_title="Analytics assistant console", page_icon="📊", layout="wide")


@st.cache_resource
def weave_client():
    """weave.init once per server process: st.cache_resource keeps the client across reruns and browser sessions.
    None with CONSOLE_NO_WEAVE (offline tests): Weave is never initialized."""
    return None if os.environ.get("CONSOLE_NO_WEAVE") else weave.init(WEAVE_PROJECT)


@st.cache_data
def question_bank() -> dict[str, dict]:
    """Every templated factory question by key, with its gold SQL (same phrasing as the datasets).
    Cached (st.cache_data): built once, not on every rerun."""
    return {r["key"]: r for r in enumerate_questions(DB, seed=0)}


def fy_label(y: int) -> str:
    return f"FY{y} (Apr {y} – Mar {y + 1})"


def builder() -> tuple[str | None, str]:
    """Menus in English -> (question key, English meaning).

    The key finds the templated Japanese question and its gold SQL in question_bank(); the meaning is the caption under
    the question. Each branch draws the parameter menus of one question type, in up to three columns.
    """
    kind = st.selectbox("Question type", TYPES)
    c1, c2, c3 = st.columns(3)
    if kind.startswith("Fiscal year (年度), by plant"):
        # format_func: the widget returns the value (the year) and shows its label. index=2 selects FY2025, so the
        # default question is FY2025 production by plant (tests/test_console.py asks it)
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
    # only the months the data covers (Apr 2023 to Mar 2026) have a question
    valid = [mo for mo in range(1, 13) if f"reiwa|{n}|{mo}" in question_bank()]
    mo = c2.selectbox("Month", valid)
    return f"reiwa|{n}|{mo}", f"Total production in {2018 + n}-{mo:02d} (令和{n}年{mo}月)"


def model_args(cfg: dict) -> dict:
    """A preset as draft_answer's arguments. extra_body goes with it: the Qwen3.8 presets turn thinking off there, as
    in the evaluations (W&B Inference runs Qwen3.8 with thinking on unless told otherwise)."""
    return {"model_name": cfg["model_name"], "base_url": cfg["base_url"],
            "api_key_env": cfg.get("api_key_env", "WANDB_API_KEY"),
            # W&B Inference bills usage to a team/project: make_client sends it as the OpenAI-Project header
            "project": WEAVE_PROJECT if "wandb.ai" in cfg["base_url"] else None,
            "extra_body": cfg.get("extra_body")}


def menu(ps: dict[str, dict]) -> list[str]:
    """The models offered: the W&B Inference presets, the report's first (self-hosted and local presets need servers
    this demo doesn't start)."""
    served = [k for k, cfg in ps.items() if cfg.get("base_url") == WANDB_INFERENCE]
    return [k for k in FEATURED if k in served] + [k for k in served if k not in FEATURED]


async def ask(question: str, route: dict) -> tuple[dict, object]:
    """One turn of the console's Weave conversation. Returns (result, draft call or None for a cascade).

    The two-model routes (cascade and agreement gate) make one draft call per model, so there is no single call to
    link to or to put feedback on.
    """
    call = None
    # The policy, shared by the three routes. agent_spans: every model call and tool call becomes a span of this turn.
    kw = {"threshold": route["threshold"], "guard": route["guard"], "n": route["n"], "glossary": route["glossary"],
          "agent_spans": True}
    # The same conversation_id all session long: the Agents view shows the session's questions as one conversation.
    # traffic=production on every call of this question: the Weave monitors' filter (scripts/setup_monitors.py).
    with weave.attributes({"traffic": "production"}), \
            weave.start_conversation(agent_name=AGENT, conversation_id=st.session_state.conversation_id):
        # One turn: this question and its answer. system_instructions is the base prompt; each model-call span
        # records the exact prompt, glossary included.
        with weave.start_turn(user_message=question, model=route["label"], agent_name=AGENT,
                              system_instructions=[A.SYSTEM]) as turn:
            try:
                if route.get("agreement"):
                    # answer_agreement sets each model's threshold itself (a threshold here would clash): the policy
                    # threshold becomes large_threshold, the bar for the large model to answer alone
                    kw.pop("threshold")
                    # the tiers' model arguments, student then large, as answer_agreement's first two arguments
                    result = await A.answer_agreement(*(cfg for _, cfg in route["tiers"]), question, DB,
                                                      large_threshold=route["threshold"], **kw)
                elif route["cascade"]:
                    # tiers in order: the first one that doesn't escalate answers
                    result = await A.answer_cascade(route["tiers"], question, DB, **kw)
                else:
                    # one model: also returns its draft call, for the trace link and the feedback buttons
                    result, call = await A.guarded_answer(question, DB, **kw, **model_args(route["cfg"]))
                # Custom attributes on the turn span, as in scripts/simulate_traffic.py: Signals and Agent Lens tags
                # can read them and dashboards can filter on them; ja_sql.source marks the console's turns
                turn.set_attributes({"ja_sql.escalated": result["escalated"], "ja_sql.confidence": result["confidence"],
                                     "ja_sql.guard_verdict": result.get("guard_verdict", "n/a"),
                                     "ja_sql.escalation_reason": result.get("escalation_reason") or "none",
                                     "ja_sql.tier": result.get("tier", "single"), "ja_sql.source": "console"})
                # the reply the manager gets (the answer or the escalation message) as the turn's output
                turn.record(output_messages=[Message.assistant(result["answer"] or "(回答なし)")])
            except Exception as e:
                # mark the turn failed in Weave, then let main() show the error
                turn.record_error(e)
                raise
    return result, call


def trace_url(call) -> str | None:
    """The call's Weave URL; None offline (CONSOLE_NO_WEAVE), where calls have no ID."""
    try:
        return call.ui_url if call is not None and getattr(call, "id", None) else None
    except ValueError:  # ui_url raises ValueError when it can't build a link (no ID, or a project it can't parse)
        return None


def cost_usd(result: dict) -> float | None:
    """The question's cost in dollars: the tokens of every model that ran (all samples, every tier) at prices.json
    rates. None when a model has no price, rather than a total that leaves it out."""
    prices, total = load_prices(), 0.0
    for m, (i, o) in (result.get("usage_by_model") or {}).items():
        p = price_for(m, prices)
        if not p:
            return None
        total += (i * p[0] + o * p[1]) / 1e6  # prices are USD per 1M tokens, [input, output]
    return total


def render(entry: dict) -> None:
    """Draw one answer: the decision, five headline numbers, then what the manager receives (left) and how the agent
    got there (right). With two models, confidence and SQL are those of the result returned: the tier that answered,
    or the last one tried (cascade), and the large model (agreement gate, whose answer is the one shown)."""
    r, q, gold = entry["result"], entry["question"], entry["gold"]
    n = entry["route"]["n"]
    # confidence is the share of the n samples in the winning group: back to a count, for "k/n agree"
    agree = round(r.get("confidence", 0.0) * n)
    if r["escalated"]:
        # no reason at all means no draft produced SQL, hence the default text
        st.warning(f"**Handed to an analyst** (担当者に確認します): {REASONS.get(r.get('escalation_reason'), 'no usable SQL')}.")
    else:
        st.success("**Answered automatically.**")

    # Checked again on the final SQL for the date ranges; the result itself keeps only the verdict
    check = calendar_check(q, r.get("sql"))
    m = st.columns(5)
    m[0].metric("Confidence", f"{agree}/{n} agree")
    m[1].metric("年度 guardrail", check["verdict"])
    m[2].metric("Latency", f"{entry['latency']:.1f} s")
    usd = entry["cost"]
    m[3].metric("Cost / question", "-" if usd is None else f"${usd:.4f}")
    if gold:  # only for a menu question asked unchanged (main() scores it)
        m[4].metric("Ground truth", "✅ correct" if gold["correct"] else f"❌ {gold['failure_type']}")
    else:
        m[4].metric("Ground truth", "n/a (free text)")

    left, right = st.columns([3, 2])
    with left:
        # the answer, or the escalation message; agent.decide() keeps the held-back answer in auto_answer
        st.markdown("**What a manager receives**")
        st.write(r["answer"] or "(回答なし)")
        if r["escalated"] and r.get("auto_answer"):
            with st.expander("What the model would have said (held back)"):
                st.write(r["auto_answer"])
        if r.get("sql"):
            st.markdown("**Final SQL**")
            st.code(r["sql"], language="sql")
            # run the final SQL again (read-only) to show its result with column names: the result keeps rows only
            rows, cols, err = run_sql(A.db_path(DB), r["sql"])
            if not err and rows:
                st.dataframe([dict(zip(cols, row)) for row in rows[:20]], width="stretch")
    with right:
        st.markdown("**年度 guardrail**")
        exp, found = check.get("expected"), check.get("found")
        st.write(f"Question means: `{exp[0]} → {exp[1]}`" if exp else "Question names no period.")
        st.write(f"SQL covers: `{found[0]} → {found[1]}`" if found else "SQL has no readable date bounds.")
        st.caption(f"Verdict: {check['verdict']}" + (f" ({check['reason']})" if check.get("reason") else ""))
        if r.get("tier"):  # two-model routes only: student, large, agree or analyst
            st.markdown(f"**Route taken:** {r['tier']}")
        with st.expander(f"Agent steps ({len(r.get('tool_log', []))} tool calls in the chosen sample)", expanded=True):
            # The tool calls of the sample shown (one from the winning group). recovered: a call the model wrote as
            # text, read back by agent.recover_tool_calls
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
    """The sidebar: who answers, and the answer policy. Returns the route ask() runs: the model arguments (one
    preset, or the student and large tiers), n, threshold, guard mode, glossary, and a label for the trace."""
    ps = presets()
    names = menu(ps)
    sb = st.sidebar
    sb.header("Route")
    who = sb.radio("Who answers?", ["One model", "Cascade: student → large → analyst",
                                    "Agreement gate: both models answer; automate when they agree"])
    # the agreement gate has two tiers as well, so cascade is True for it too; ask() checks agreement first
    cascade, agreement = who != "One model", who.startswith("Agreement")

    def pick(label, env, fallback):
        """A model menu preselected from an environment variable, else the fallback; the first entry if neither is
        offered."""
        want = os.environ.get(env, fallback)
        return sb.selectbox(label, names, index=names.index(want) if want in names else 0)

    sb.header("Policy")
    # the samples' agreement is the confidence (with 1 sample: 1.0 when it wrote SQL, else 0.0)
    n = sb.select_slider("Samples per question (confidence)", [1, 3, 5], value=3)
    # 0.6 = a majority: 2 of 3, or 3 of 5
    threshold = 1.0 if sb.radio("Answer when", ["all samples agree", "a majority agrees"]) == "all samples agree" else 0.6
    # mismatch: escalate when the SQL's period differs from the question's; strict: also when the SQL's dates can't
    # be read; off: never escalate for the period (the verdict still shows)
    guard = sb.selectbox("年度 guardrail", ["mismatch", "strict", "off"])
    # agent.GLOSSARY: the business-calendar rules (年度, 上期/下期, 四半期, 令和) added to the system prompt
    glossary = sb.checkbox("Business-calendar glossary in the prompt", value=True)
    if cascade:
        student, large = pick("Student (answers first)", "CONSOLE_STUDENT", "sft-qwen38-27b"), \
            pick("Large model (fallback)", "CONSOLE_LARGE", "gpt-oss-120b")
        tiers = [("student", model_args(ps[student])), ("large", model_args(ps[large]))]
        label = f"{student} + {large} (agree)" if agreement else f"{student} → {large}"
        return {"cascade": True, "agreement": agreement, "tiers": tiers, "label": label, "n": n,
                "threshold": threshold, "guard": guard, "glossary": glossary}
    model = pick("Model", "CONSOLE_MODEL", "sft-qwen38-27b")
    # cfg is the preset itself: ask() turns it into model arguments
    return {"cascade": False, "cfg": ps[model], "label": model, "n": n, "threshold": threshold, "guard": guard,
            "glossary": glossary}


def main() -> None:
    """Draw the page; on a click, ask the question and keep the answer in the session's history."""
    st.title("📊 Plant analytics assistant")
    st.caption("Japanese business questions answered from the factory database: answered automatically when confident "
               "and the 年度 guardrail passes, otherwise handed to an analyst. Every question is traced in Weave.")
    weave_client()  # weave.init on the first run only (cached)
    # Kept across reruns for this browser session: its Weave conversation, and every answer, newest first
    st.session_state.setdefault("conversation_id", f"console-{uuid.uuid4().hex[:8]}")
    st.session_state.setdefault("history", [])
    route = sidebar_route()

    bank = question_bank()
    key, meaning = builder()
    row = bank.get(key)
    # The widget key holds the question key: a new menu choice gets a fresh text area with its question, and an edit
    # survives reruns until the menus change
    question = st.text_area("Question (Japanese; edit it or type your own)", value=row["question"] if row else "",
                            key=f"q-{key}", height=70)
    st.caption(f"Means: {meaning}" if row and question == row["question"] else "Free-text question: no ground truth.")

    # True only in the rerun the click starts: the answer goes into history, so later reruns still show it
    if st.button("Ask the assistant", type="primary", disabled=not question.strip()):
        t0 = time.monotonic()
        with st.spinner(f"{route['label']}: {route['n']} samples, tool calls, guardrail…"):
            try:
                # the agent is async (the samples run in parallel): run it to the end here
                result, call = asyncio.run(ask(question.strip(), route))
            except Exception as e:  # noqa: BLE001 - show the failure to the viewer instead of a stack trace
                st.error(f"The model call failed: {type(e).__name__}: {str(e)[:300]}")
                return
        # Ground truth only for the menu's question, unchanged: execution_accuracy runs the gold SQL and the agent's
        # SQL on the database and compares their rows
        gold = None
        if row and question.strip() == row["question"]:
            gold = execution_accuracy(result, row["gold_sql"], row["ordered"], DB, row["category"])
        # latency: the whole question (every sample, every tier); call: kept for the feedback buttons on later reruns
        entry = {"question": question.strip(), "result": result, "route": route, "gold": gold,
                 "gold_sql": row["gold_sql"] if row else None, "latency": time.monotonic() - t0,
                 "cost": cost_usd(result), "trace_url": trace_url(call), "call": call}
        st.session_state.history.insert(0, entry)

    if st.session_state.history:
        latest = st.session_state.history[0]
        st.divider()
        render(latest)
        call = latest.get("call")
        # Feedback needs one draft call (the one-model route) and Weave on. The buttons' key holds the history length,
        # so each new answer gets fresh buttons; a click reruns the page and lands here with the same latest answer.
        if call is not None and weave_client() is not None:
            f1, f2, _ = st.columns([1, 1, 6])
            for col, emoji in ((f1, "👍"), (f2, "👎")):
                if col.button(emoji, key=f"fb-{emoji}-{len(st.session_state.history)}"):
                    call.feedback.add_reaction(emoji)  # written on the draft call, as feedback in Weave
                    st.toast(f"{emoji} saved on the trace in Weave")
        st.divider()
        st.subheader("This session")
        # one row per question asked in this browser session
        st.dataframe([{
            "question": e["question"][:40], "route": e["route"]["label"],
            "decision": "escalated" if e["result"]["escalated"] else "answered",
            "confidence": f"{round(e['result'].get('confidence', 0) * e['route']['n'])}/{e['route']['n']}",
            "guardrail": e["result"].get("guard_verdict", "n/a"),
            "ground truth": "-" if not e["gold"] else ("correct" if e["gold"]["correct"] else e["gold"]["failure_type"]),
            "latency_s": round(e["latency"], 1), "cost_usd": None if e["cost"] is None else round(e["cost"], 5),
        } for e in st.session_state.history], width="stretch")


# Streamlit runs this file as a script, top to bottom, on every rerun: each run draws the page again
main()
