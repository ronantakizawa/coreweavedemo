"""Offline tests for the translation checks (selfhosted/translate_questions.py): which values must survive, and when a
translation is flagged. Run: python tests/test_translate.py

These checks guard the BIRD questions machine-translated into Japanese (the BIRD-SQL-Japanese dataset: training data
and the BIRD dev test set): a value the SQL compares against ('France') must survive translation, or the gold SQL no
longer answers the Japanese question. The last test covers the dataset's v1.1 annotations (scripts/annotate_bird_ja.py).
"""
import sys
from pathlib import Path

# translate_questions is in selfhosted/, annotate_bird_ja in scripts/
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("selfhosted", "scripts")]
from translate_questions import flags, guidelines, keep_values  # noqa: E402


def item(question: str, sql: str) -> dict:
    """A translation item as `prepare` builds it: the English question, its SQL and the values to keep."""
    return {"question": question, "sql": sql, "keep": keep_values(question, sql)}


def test_keep_values():
    """The values to keep: SQL string literals found in the question, spelled as the question spells them."""
    assert keep_values("How many car makers are there in france?",
                       "SELECT count(*) FROM car_makers WHERE country = 'France'") == ["france"]
    # double-quoted values (Spider style), LIKE patterns, and literals not in the question
    assert keep_values('Find songs by "Love Will Tear Us Apart" fans',
                       'SELECT * FROM t WHERE a = "Love Will Tear Us Apart" AND b LIKE \'%rock%\'') == ["Love Will Tear Us Apart"]
    assert keep_values("Show all schools", "SELECT * FROM schools WHERE status = 'Active'") == []
    assert keep_values("x", "SELECT 1 WHERE a = 'b'") == []  # single characters are ignored


def test_flags():
    """What gets a translation flagged; harmless differences (case, full-width or kanji digits) don't."""
    it = item("What is the minimum weight of the car with 8 cylinders produced in 1974 in france?",
              "SELECT min(weight) FROM cars WHERE cylinders = 8 AND year = 1974 AND country = 'France'")
    assert flags(it, "「France」で1974年に生産された8気筒の自動車の最小重量は？") == []  # case may follow the database
    assert flags(it, "１９７４年にfranceで生産された八気筒の車の最小重量は？") == []  # full-width and kanji numbers
    assert "missing_value" in flags(it, "フランスで1974年に生産された8気筒の車の最小重量は？")  # value translated
    assert "missing_number" in flags(it, "franceで生産された8気筒の車の最小重量は？")
    assert flags(it, "") == ["empty"]
    assert "untranslated" in flags(it, it["question"])
    assert "loop" in flags(it, "france 1974 8 " + "ああああああああああ")
    assert "multiline" in flags(it, "franceの1974年の8気筒車の最小重量は？\n(translation)")


def test_guidelines_name_the_values():
    """The translation prompt names each value to keep, and asks to keep numbers only when the question has one."""
    it = item("How many singers are from france?", "SELECT count(*) FROM singer WHERE country = 'France'")
    g = guidelines(it)
    assert '"france"' in g and "Keep these values" in g and "numbers" not in g


def test_numbers_at_the_end_of_a_sentence():
    # a number before the final period is checked; thousands separators don't count as a change
    # (such a number went unchecked until the NUMBER pattern's fix of 2026-12-10)
    it = item("Give the name of the movie with a revenue of 559852396.", "SELECT title FROM movie WHERE revenue = 559852396")
    assert "missing_number" not in flags(it, "収益が559,852,396の映画の名前を教えてください。")
    assert "missing_number" in flags(it, "収益が最も高い映画の名前を教えてください。")
    it = item("Give the player id of the player in the match 501219.", "SELECT player_id FROM ball WHERE match_id = 501219")
    # the translation drops the match id (BIRD train 1890)
    assert "missing_number" in flags(it, "試合の中でノンストライカー側に最も長くいた選手のプレイヤーIDを教えてください。")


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


if __name__ == "__main__":  # plain asserts: every test runs in order, the first failure stops the run
    for test in (test_keep_values, test_flags, test_guidelines_name_the_values, test_numbers_at_the_end_of_a_sentence,
                 test_annotation_kinds_and_numbers):
        test()
    print("translation tests passed")
