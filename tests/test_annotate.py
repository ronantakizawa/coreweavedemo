"""Offline test of the BIRD-SQL-Japanese v1.1 annotations (scripts/annotate_bird_ja.py): what kind of value a
translation lost, and how the English question's numbers came through. Run: python tests/test_annotate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_annotation_kinds_and_numbers():
    # BIRD-SQL-Japanese v1.1: what kind of value was lost, and how the numbers came through
    from annotate_bird_ja import number_check, value_kind
    assert value_kind("Ca", "Average sales in California stores?", "WHERE state = 'CA'") == "not_a_word_in_english"
    assert value_kind("phone", "complaints made by phone?", "WHERE via = 'Phone'") == "common_word"
    assert value_kind("Orange", "schools in Orange County?", "WHERE county = 'Orange'") == "name"
    assert value_kind("NBA", "served more than 2 NBA teams", "WHERE lgID = 'NBA'") == "code_or_date"
    # a minimal dataset row: the English question, its Japanese translation, the question id
    row = lambda en, ja, i=0: {"question_original": en, "question": ja, "question_id": i}  # noqa: E731
    assert number_check(row("How many tables?", "テーブルはいくつ？"), "dev") == "none"
    assert number_check(row("Revenue of 559852396.", "収益が559,852,396の"), "dev") == "reformatted"
    assert number_check(row("Released on 07/13/2007?", "2007年7月13日にリリース"), "dev") == "reformatted"
    assert number_check(row("at least 1 Billion", "10億ドル以上", 438), "train") == "converted"  # reviewed by hand
    # The same change in a row nobody reviewed stops the build (SystemExit), so a data change can't silently relabel a
    # row. The AssertionError isn't caught by the except: it fails the test if number_check returns.
    try:
        number_check(row("at least 1 Billion", "10億ドル以上", 99999), "train")
        raise AssertionError("an unreviewed change must stop the build")
    except SystemExit:
        pass


if __name__ == "__main__":
    test_annotation_kinds_and_numbers()
    print("annotation tests passed")
