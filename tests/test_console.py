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


def main() -> None:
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
