"""Offline test of the console's business-case page (no API key, no network). Needs the evaluations in results/.
Run: python tests/test_business_page.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["CONSOLE_NO_WEAVE"] = "1"
sys.path.insert(0, str(ROOT / "src"))
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGE = str(ROOT / "app" / "pages" / "1_Business_case.py")


def main() -> None:
    if not any((ROOT / "results").glob("*_t0.jsonl")):
        print("SKIPPED: no evaluations in results/")
        return
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    assert not at.exception, at.exception
    deploy = next(h.value for h in at.subheader if h.value.startswith("Deploy"))
    saving = {m.label: m.value for m in at.metric}["Monthly saving after AI cost"]
    names = list(at.dataframe[0].value["Configuration"])
    print("default assumptions:", deploy, "|", saving, "|", names)
    # the report's configurations only: the factory test on W&B Inference, no self-hosted runs, no other test sets
    assert not any("vllm" in n or "probe" in n or "_ja" in n for n in names), names
    if len(names) == 5:  # the W&B Inference results are in results/: the report's recommendation
        assert deploy == "Deploy: gpt-oss-120b + glossary", deploy

    # 1,000x the volume: the saving scales up
    at.sidebar.select_slider[0].set_value(1_000_000).run()
    assert not at.exception, at.exception
    big = {m.label: m.value for m in at.metric}["Monthly saving after AI cost"]
    print("1,000,000 questions/month:", big)
    assert big != saving

    # no tolerance for wrong answers: the page must still render (it may recommend nothing)
    at.sidebar.select_slider[2].set_value(0.0).run()
    assert not at.exception, at.exception
    print("BUSINESS PAGE TESTS PASSED")


if __name__ == "__main__":
    main()
