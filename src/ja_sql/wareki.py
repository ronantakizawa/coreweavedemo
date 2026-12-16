"""Era years (和暦) to Western years, so neither the model nor the 年度 guardrail has to do calendar arithmetic.

Japanese dates often count years by imperial era: 令和7年 is 2025, 平成31年 is 2019, and 令和元年 (元年, the first
year) is 2019. The glossary's rule for 令和 isn't enough: in a test on Dec 16, 2026 (28 questions, 3 samples each),
the fine-tuned 27B read every era year standing alone (令和6年, 令和七年, 平成30年) as a fiscal year or part of one, and
fiscal Q4 with an era year as October to December; gpt-oss-120b read the year alone as a fiscal year in 4 of 12
samples. Both get
these periods right with Western years. So the agent rewrites era years before the model sees the question
(agent.run_episode), and the guardrail reads the question through the same function (calendar_guard.expected_range).

to_western rewrites an era and its year number and leaves the rest of the text as written:
  令和7年度第4四半期 -> 2025年度第4四半期     平成31年4月 -> 2019年4月     令和元年 -> 2019年     R7.4.1 -> 2025.4.1
What it reads:
  - the eras 明治, 大正, 昭和, 平成 and 令和, their one-character signs (㍾ ㍽ ㍼ ㍻ ㋿), and the letters M, T, S, H and R
    (R7年度) when the letter doesn't follow another letter or digit (PR7年 stays);
  - the year number as 元, digits (full-width too: 令和７年) or kanji (令和七年, 平成三十一年, or digit by digit: 平成三一年);
  - a year followed by 年 (so 年度 too), or by a dotted month and day (R7.4.1, 令和7/4/1; R7.4 alone could be a version
    number and stays).
Everything else stays: 令和の時代, R2D2, H2O, S3バケット, 令和0年. The year is plain arithmetic (the year before the
era began + N), so a year past an era's end keeps counting: 平成32年 = 2020, as some documents written before the
change to 令和 say.
"""
import re

# The year before each era's first year: 令和N年 = 2018 + N (令和 began on May 1, 2019)
ERA_BASE = {"明治": 1867, "大正": 1911, "昭和": 1925, "平成": 1988, "令和": 2018}
# The one-character era signs (Unicode's squared era names) and the letters forms use (R7年度 = 令和7年度)
_SIGNS = {"㍾": "明治", "㍽": "大正", "㍼": "昭和", "㍻": "平成", "㋿": "令和"}
_LETTERS = {"M": "明治", "T": "大正", "S": "昭和", "H": "平成", "R": "令和"}
_FULL_WIDTH_LETTERS = str.maketrans("ＭＴＳＨＲ", "MTSHR")
_KANJI_DIGITS = {c: i for i, c in enumerate("〇一二三四五六七八九")}

_DIGIT = "0-9０-９"
_YEAR = re.compile(
    # the era: a name, a sign, or a letter that doesn't follow another letter or digit
    rf"(?P<era>明治|大正|昭和|平成|令和|[㍾㍽㍼㍻㋿]|(?<![A-Za-zＡ-Ｚａ-ｚ{_DIGIT}])[MTSHRＭＴＳＨＲ])"
    # the year number; spaces around it go with the match, so 「令和 7 年」 becomes 「2025年」
    rf"\s*(?P<num>元|[{_DIGIT}]{{1,2}}|[〇一二三四五六七八九十]{{1,4}})\s*"
    # then 年 (年度 too), or a dotted month and day
    rf"(?=年|[./．／][{_DIGIT}]{{1,2}}[./．／][{_DIGIT}]{{1,2}}(?![{_DIGIT}]))")


def _number(s: str) -> int | None:
    """An era year's number: 元 = 1; digits, full-width too; kanji, by place (三十一) or digit by digit (三一)."""
    if s == "元":
        return 1
    if s[0] not in _KANJI_DIGITS and s[0] != "十":
        return int(s)  # int() reads full-width digits as well
    if "十" not in s:
        return int("".join(str(_KANJI_DIGITS[c]) for c in s))
    tens, _, ones = s.partition("十")
    if len(tens) > 1 or len(ones) > 1 or "〇" in (tens, ones) or ones == "十":
        return None  # not a number (十十, 二三十)
    return (_KANJI_DIGITS[tens] if tens else 1) * 10 + (_KANJI_DIGITS[ones] if ones else 0)


def _western(m: re.Match) -> str:
    era = m["era"].translate(_FULL_WIDTH_LETTERS)
    n = _number(m["num"])
    if not n:  # 令和0年, or kanji that isn't a number: leave the text as it was
        return m[0]
    return str(ERA_BASE[_SIGNS.get(era) or _LETTERS.get(era) or era] + n)


def to_western(text: str) -> str:
    """The text with each era year written as a Western year (the module docstring lists the forms)."""
    return _YEAR.sub(_western, text) if text else text
