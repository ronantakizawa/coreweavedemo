"""Offline test of the Streamlit console with a fake model (no API key, no Weave).

Run: python tests/test_console.py
Case 1: the fake model writes the gold SQL -> answered automatically, 3/3 agree, ground truth correct.
Case 2: it reads 年度 as the calendar year -> confident but blocked by the guardrail, ground truth wrong.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["CONSOLE_NO_WEAVE"] = "1"
os.environ["CONSOLE_MODEL"] = "deepseek-v4.1-flash"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from streamlit.testing.v1 import AppTest  # noqa: E402

import ja_sql.agent as A  # noqa: E402
from ja_sql.questions import enumerate_questions  # noqa: E402
from test_guard_cascade import FakeClient  # noqa: E402

# The console's default menu selection: fiscal year 2025, production volume, by plant.
ROW = {r["key"]: r for r in enumerate_questions("factory", seed=0)}["fiscal_year|2025|qty|by_site"]
WRONG = ROW["gold_sql"].replace("-04-01", "-01-01").replace("-03-31", "-12-31")


def ask_with(sql: str) -> AppTest:
    A.make_client = lambda *a, **k: FakeClient(sql)
    at = AppTest.from_file(str(ROOT / "app" / "console.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Ask the assistant").click().run()
    assert not at.exception, at.exception
    return at


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def w_and_b_inference_defaults() -> None:
    """Without CONSOLE_MODEL the console answers with the fine-tuned 27B on W&B Inference, and its request carries the
    preset's extra_body (thinking off, as in the evaluations); the menus offer W&B Inference presets only, the report's
    models first."""
    seen = []
    real = A.sample_answers

    async def spy(client, model, question, db, **kw):
        seen.append((model, kw.get("extra_body")))
        return await real(client, model, question, db, **kw)

    A.sample_answers, chosen = spy, os.environ.pop("CONSOLE_MODEL")
    try:
        at = ask_with(ROW["gold_sql"])
    finally:
        A.sample_answers, os.environ["CONSOLE_MODEL"] = real, chosen
    model = next(s for s in at.sidebar.selectbox if s.label == "Model")
    print("menu:", model.options, "| default:", model.value, "| request:", seen)
    assert model.value == "sft-qwen38-27b" and model.options[:3] == ["sft-qwen38-27b", "gpt-oss-120b", "qwen3.8-27b"]
    assert not any(o.startswith(("vllm-", "local-")) for o in model.options), model.options
    assert seen == [("wandb-artifact:///ronantakizawa-demo/ja-text2sql/ja-sql-qwen38-27b:step1",
                     {"chat_template_kwargs": {"enable_thinking": False}})], seen
    assert metrics(at)["Ground truth"] == "✅ correct"


def main() -> None:
    w_and_b_inference_defaults()
    at = ask_with(ROW["gold_sql"])
    m = metrics(at)
    print("case 1:", [s.value[:40] for s in at.success], m)
    assert at.success and m["Confidence"] == "3/3 agree" and m["年度 guardrail"] == "ok" and m["Ground truth"] == "✅ correct"

    at = ask_with(WRONG)
    m = metrics(at)
    print("case 2:", [w.value[:60] for w in at.warning], m)
    assert at.warning and "guardrail" in at.warning[0].value and m["年度 guardrail"] == "mismatch"
    assert m["Ground truth"].startswith("❌")
    print("CONSOLE TESTS PASSED")


if __name__ == "__main__":
    main()
