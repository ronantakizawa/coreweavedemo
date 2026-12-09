"""Offline tests for the translation checks (scripts/translate_questions.py): which values must survive, and when a
translation is flagged. Run: python tests/test_translate.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from translate_questions import flags, guidelines, keep_values  # noqa: E402


def item(question: str, sql: str) -> dict:
    return {"question": question, "sql": sql, "keep": keep_values(question, sql)}


def test_keep_values():
    assert keep_values("How many car makers are there in france?",
                       "SELECT count(*) FROM car_makers WHERE country = 'France'") == ["france"]
    # double-quoted values (Spider style), LIKE patterns, and literals not in the question
    assert keep_values('Find songs by "Love Will Tear Us Apart" fans',
                       'SELECT * FROM t WHERE a = "Love Will Tear Us Apart" AND b LIKE \'%rock%\'') == ["Love Will Tear Us Apart"]
    assert keep_values("Show all schools", "SELECT * FROM schools WHERE status = 'Active'") == []
    assert keep_values("x", "SELECT 1 WHERE a = 'b'") == []  # single characters are ignored


def test_flags():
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
    it = item("How many singers are from france?", "SELECT count(*) FROM singer WHERE country = 'France'")
    g = guidelines(it)
    assert '"france"' in g and "Keep these values" in g and "numbers" not in g


if __name__ == "__main__":
    test_keep_values(); test_flags(); test_guidelines_name_the_values()
    print("translation tests passed")
