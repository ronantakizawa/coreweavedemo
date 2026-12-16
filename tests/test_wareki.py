"""Offline checks for era years (和暦): wareki.to_western, and the 年度 guardrail reading era years through it. No API
key or network needed.

Run: python tests/test_wareki.py
What it protects: every era form the module reads becomes the right Western year (eras 明治 to 令和, 元年, kanji and
full-width numbers, the letters R/H/S, the era signs, dotted dates); text that only looks like an era year stays as
written (R2D2, S3バケット, PR7年); and the guardrail expects the right period for era questions, including the forms
the models misread in the Dec 16, 2026 test (an era year alone, fiscal Q4), with no false alarm on a 令和 range.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ja_sql.calendar_guard import calendar_check  # noqa: E402
from ja_sql.wareki import to_western  # noqa: E402

CONVERTED = {
    "令和7年度の生産数は？": "2025年度の生産数は？",
    "令和6年度第4四半期": "2024年度第4四半期",
    "令和元年5月": "2019年5月",
    "令和元年度": "2019年度",
    "平成31年4月": "2019年4月",
    "平成30年": "2018年",
    "平成32年": "2020年",  # past the era's end: the arithmetic continues, as documents written before 令和 say
    "昭和64年1月7日": "1989年1月7日",
    "大正15年": "1926年",
    "明治45年": "1912年",
    "令和七年": "2025年",
    "令和十年": "2028年",
    "平成二十年": "2008年",
    "平成三十一年": "2019年",
    "平成三一年": "2019年",  # kanji digit by digit
    "令和７年度": "2025年度",
    "Ｒ７年度": "2025年度",
    "R7年度第1四半期": "2025年度第1四半期",
    "H31年": "2019年",
    "S64年": "1989年",
    "㋿7年": "2025年",
    "㍻31年": "2019年",
    "令和 7 年度": "2025年度",
    "R7.4.1から": "2025.4.1から",
    "令和7/4/1": "2025/4/1",
    "H31.4.30": "2019.4.30",
    "令和6年10月から令和6年12月まで": "2024年10月から2024年12月まで",
    "大阪工場の令和七年の生産数": "大阪工場の2025年の生産数",
}
# Text that only looks like an era year
UNCHANGED = ["令和の時代", "R2D2", "H2O", "S3バケットの容量", "令和0年", "PR7年", "AR7年度", "7R7年", "R7.4", "R7",
             "2025年度", "第7工場の2024年", "令和十十年", ""]


def test_to_western():
    for text, want in CONVERTED.items():
        assert to_western(text) == want, (text, to_western(text), want)
    for text in UNCHANGED:
        assert to_western(text) == text, (text, to_western(text))
    print(f"wareki: {len(CONVERTED)} era forms converted, {len(UNCHANGED)} look-alikes left as written")


def sql(lo: str, hi: str) -> str:
    return f"SELECT SUM(\"生産数\") FROM \"生産実績\" WHERE \"生産日\" BETWEEN '{lo}' AND '{hi}'"


def test_guard_reads_era_years():
    """(question, the period it names, a wrong period a model could write). The wrong ones are the Dec 16 test's
    misreadings: an era year alone read as a fiscal year (or part of one), fiscal Q4 read as October to December."""
    cases = [
        ("令和7年度の生産数は？", ("2025-04-01", "2026-03-31"), ("2025-01-01", "2025-12-31")),
        ("令和6年度上期の不良数は？", ("2024-04-01", "2024-09-30"), ("2024-01-01", "2024-06-30")),
        ("令和6年度下期の不良数は？", ("2024-10-01", "2025-03-31"), ("2024-07-01", "2024-12-31")),
        ("令和6年度第4四半期の停止時間は？", ("2025-01-01", "2025-03-31"), ("2024-10-01", "2024-12-31")),
        ("令和６年度第４四半期の停止時間は？", ("2025-01-01", "2025-03-31"), ("2024-10-01", "2024-12-31")),
        ("R7年度第1四半期の停止時間は？", ("2025-04-01", "2025-06-30"), ("2024-04-01", "2024-06-30")),
        ("令和6年の生産数の合計は？", ("2024-01-01", "2024-12-31"), ("2024-04-01", "2025-03-31")),
        ("大阪工場の令和七年の生産数を合計してください。", ("2025-01-01", "2025-12-31"), ("2025-04-01", "2026-03-31")),
        ("令和7年4月の生産数の合計は？", ("2025-04-01", "2025-04-30"), ("2026-04-01", "2026-04-30")),
        ("令和元年5月の生産数の合計は？", ("2019-05-01", "2019-05-31"), ("2018-05-01", "2018-05-31")),
        ("令和元年度の生産数の合計は？", ("2019-04-01", "2020-03-31"), ("2019-01-01", "2019-12-31")),
        ("平成30年度の生産数の合計は？", ("2018-04-01", "2019-03-31"), ("2018-01-01", "2018-12-31")),
        ("平成31年4月の生産数の合計は？", ("2019-04-01", "2019-04-30"), ("2049-04-01", "2049-04-30")),
        ("平成30年の生産数の合計は？", ("2018-01-01", "2018-12-31"), ("2018-04-01", "2019-03-31")),
    ]
    for q, right, wrong in cases:
        assert calendar_check(q, sql(*right))["verdict"] == "ok", (q, calendar_check(q, sql(*right)))
        assert calendar_check(q, sql(*wrong))["verdict"] == "mismatch", (q, calendar_check(q, sql(*wrong)))
    # A range written in era years is n/a, as in Western years: no false alarm on the right answer
    q = "令和7年4月から令和8年3月までの生産数の合計は？"
    assert calendar_check(q, sql("2025-04-01", "2026-03-31"))["verdict"] == "n/a"
    print(f"guardrail: {len(cases)} era questions read (right SQL ok, misreading mismatch); a 令和 range is n/a")


if __name__ == "__main__":
    test_to_western()
    test_guard_reads_era_years()
    print("ALL WAREKI TESTS PASSED")
