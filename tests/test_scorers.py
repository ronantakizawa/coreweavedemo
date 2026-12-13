"""Offline test of the grounding scorer (src/ja_sql/scorers.py answer_grounded): every number an answer states must
come from its query result, and the dates an answer writes out are not such numbers. No API key or network needed.
Run: python tests/test_scorers.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ja_sql.scorers import answer_grounded  # noqa: E402


def grounded(answer: str, rows) -> bool:
    return answer_grounded({"answer": answer, "rows": rows})["grounded"]


def test_dates_are_not_numbers():
    # gpt-oss-120b states the period with a non-breaking hyphen (U+2011): the days (31, 30) used to count as numbers
    # the query never returned
    assert grounded("2024年度（2024\u201104\u201101 から 2025\u201103\u201131）の不良数の合計は 2561 です。", [[2561]])
    assert grounded("上期（2025-04-01〜2025-09-30）の生産数は 1,234 個です。", [[1234]])
    assert grounded("2025/04/01 から 2025/09/30 までで 87 件。", [[87]])
    assert grounded("2024年4月1日から2025年3月31日までの合計は 5,000 です。", [[5000]])
    assert grounded("下期（2024年10月 1日〜2025年3月 31日）の不良数は 903 件です。", [[903]])  # spaces in a date
    assert grounded("4月1-15日の停止は 340 分でした。", [[340]])  # a range: "-15" is not minus fifteen


def test_numbers_still_checked():
    assert not grounded("2024年度の不良数の合計は 2,600 です。", [[2561]])  # a number the query didn't return
    assert not grounded("合計は 2561、平均は 45.5 です。", [[2561]])
    assert grounded("不良率は 3.12% です。", [[0.0312]])  # a ratio quoted as a percentage
    assert grounded("差は -15 でした。", [[-15]])  # a real minus sign still reads as one
    assert not grounded("", [[1]])  # no answer is never grounded


if __name__ == "__main__":
    test_dates_are_not_numbers()
    test_numbers_still_checked()
    print("scorer tests passed")
