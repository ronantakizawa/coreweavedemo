"""Offline test of the console's business-case page (no API key, no network). Needs the evaluations in results/.
Run: python tests/test_business_page.py

Streamlit's AppTest runs the page headless with the default assumptions, then moves two sliders. It protects what the
demo shows: the page renders, lists only the W&B Report's configurations (the factory test on W&B Inference),
recommends what the report recommends, follows the sliders, and still renders when no configuration meets the limit.
results/ isn't in git (make results downloads it); without it the test is skipped.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["CONSOLE_NO_WEAVE"] = "1"  # as in tests/test_console.py; this page never initializes Weave
sys.path.insert(0, str(ROOT / "src"))
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGE = str(ROOT / "app" / "pages" / "1_Business_case.py")
# The page's names for the report's five configurations (NAMES in the page)
REPORT_NAMES = {"gpt-oss-120b + glossary", "gpt-oss-120b, no glossary", "fine-tuned 27B + glossary",
                "27B, not fine-tuned, + glossary", "27B, not fine-tuned, thinking on, + glossary"}


def main() -> None:
    """Default assumptions, then 1,000,000 questions a month, then no tolerance for wrong answers."""
    if not any((ROOT / "results").glob("*_t0.jsonl")):
        print("SKIPPED: no evaluations in results/")
        return
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    assert not at.exception, at.exception
    # the recommendation: next() fails if no configuration meets the default limit
    deploy = next(h.value for h in at.subheader if h.value.startswith("Deploy"))
    saving = {m.label: m.value for m in at.metric}["Monthly saving after AI cost"]
    names = list(at.dataframe[0].value["Configuration"])  # the table's display names
    print("default assumptions:", deploy, "|", saving, "|", names)
    # the report's configurations only, each once: the factory test on W&B Inference. A self-hosted run would repeat
    # a name (label() drops the "vllm-" prefix), and another test set would show a name outside the report's five
    # (for example "...-factory_probe"), so checking for "vllm" in the names could never fail.
    assert len(names) == len(set(names)) and set(names) <= REPORT_NAMES, names
    if len(names) == 5:  # the W&B Inference results are in results/: the report's recommendation
        assert deploy == "Deploy: gpt-oss-120b + glossary", deploy

    # 1,000x the volume: the saving scales up (select_slider[0] is Questions per month)
    at.sidebar.select_slider[0].set_value(1_000_000).run()
    assert not at.exception, at.exception
    big = {m.label: m.value for m in at.metric}["Monthly saving after AI cost"]
    print("1,000,000 questions/month:", big)
    assert big != saving

    # no tolerance for wrong answers: the page must still render (it may recommend nothing)
    # (select_slider[2] is Wrong answers the customer accepts)
    at.sidebar.select_slider[2].set_value(0.0).run()
    assert not at.exception, at.exception
    print("BUSINESS PAGE TESTS PASSED")


if __name__ == "__main__":
    main()
