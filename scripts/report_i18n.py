"""The Japanese report's translations (report_ja.json) and the checks that hold each one to its English.

build_deck_report.py --lang ja builds the Japanese report from the same blocks and figures as the English one, with
every text looked up here. report_ja.json maps the English, exactly as the code writes it, to its Japanese, in two
parts:
  text     headings, markdown, notes, callouts, chart titles, table cells, and paragraphs with links, written as
           templates with {0}, {1} where the links go (Japanese puts them elsewhere in the sentence)
  figures  every label the figures draw (report_figures.Fig.text), and the tooltips' parts
English with no translation stops the build with a list, so an edit to the English report can't leave the Japanese
one behind unnoticed: `build_deck_report.py --lang ja --strings` writes the current keys into the file, keeping the
translations it has, for translating. problems() then holds each translation to its English: the same numbers, URLs and
link placeholders, and none of the terms the report doesn't use.

The Japanese report is also edited in W&B's editor, and those edits are kept here too, so publishing doesn't undo them:
  omit             the English text of each block the Japanese report leaves out (a footnote the user deleted)
  collapse         the sections (their English titles) collapsed under their heading in the Japanese report
  removed_numbers  per translation, the English numbers the user's edit took out (a deleted bullet, ¥1,388,000
                   written 約138万円): problems() excuses those numbers only"""
import json
import re
import unicodedata
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "report_ja.json"
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")  # 98.6, 1,000, 2025: each must survive the translation as written
URL = re.compile(r"https?://[^\s)\]>\"']+")
PLACEHOLDER = re.compile(r"\{\d+\}")  # where a paragraph's links go
# Terms the English report never uses (tests/test_report.py), and their Japanese: a translation must not add them
BANNED = ("nebius", "h200", "vllm", "mcnemar", "wilson", "bootstrap", "マクネマー", "ウィルソン", "ブートストラップ",
          "デプロイ済", "本番稼働中", "harness", "ハーネス")


def load(path: Path = FILE) -> dict:
    """The translations: the report's title and description, and the two maps (empty before the first --strings)."""
    empty = {"title": "", "description": "", "text": {}, "figures": {}, "omit": [], "collapse": [], "removed_numbers": {}}
    return {**empty, **json.loads(path.read_text())} if path.exists() else empty


class Translator:
    """Looks English up in one part of report_ja.json.

    Text without a Latin letter (numbers, symbols, Japanese) passes through, and so does text that is already a
    translation: a figure label is translated before it is measured or put in a tooltip, then again when it is drawn.
    Every English text looked up is recorded in order (used), and those with no translation (missing). removed: the
    file's removed_numbers, the numbers a translation may lack because the user's edit took them out."""

    def __init__(self, table: dict, removed: dict | None = None):
        self.table = table
        self.removed = removed or {}
        self.done = {v for v in table.values() if v}
        self.used: list[str] = []
        self.missing: list[str] = []

    def __call__(self, s):
        if not isinstance(s, str) or not re.search(r"[A-Za-z]", s):
            return s
        if s not in self.table and s in self.done:
            return s
        if s not in self.used:
            self.used.append(s)
        ja = self.table.get(s)
        if not ja and s not in self.missing:
            self.missing.append(s)
        return ja or s


def shown_markers(md: str) -> int:
    """How many emphasis markers (*) CommonMark leaves on screen in md: bold or italics that didn't render. Japanese
    trips on its flanking rules: **ラベル：**本文 stays as typed, because a closing ** after punctuation must be
    followed by a space or punctuation (fix_emphasis()). 0 without markdown-it (a dependency of rich)."""
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        return 0
    return MarkdownIt("commonmark").render(md).count("*")


def fix_emphasis(md: str) -> str:
    """md with a space wherever CommonMark needs one for its bold to render: after a closing ** that follows
    punctuation and precedes a letter (**ラベル：** 本文), and before an opening ** that follows a letter and precedes
    punctuation (は **「重要」**). Lines with an odd number of ** are left as they are."""
    def punct(ch: str) -> bool:
        return unicodedata.category(ch).startswith("P")

    out = []
    for line in md.split("\n"):
        parts = line.split("**")
        for i in range(1, len(parts) - 1, 2) if len(parts) % 2 else ():  # parts[i]: a bold span's text
            inner, before, after = parts[i], parts[i - 1], parts[i + 1]
            if inner and punct(inner[-1]) and after and not after[0].isspace() and not punct(after[0]):
                parts[i + 1] = " " + after
            if inner and punct(inner[0]) and before and not before[-1].isspace() and not punct(before[-1]):
                parts[i - 1] = before + " "
        out.append("**".join(parts))
    return "\n".join(out)


def problems(tr: Translator) -> list[str]:
    """What is wrong with the translations tr looked up: none missing; each keeps its English's numbers (as written,
    except those the user's edit took out: tr.removed), URLs and link placeholders; none adds a banned term or a standalone "dev"; none leaves emphasis markers on screen
    that its English renders (shown_markers())."""
    out = [f"no translation: {s!r}" for s in tr.missing]
    for en in tr.used:
        ja = tr.table.get(en)
        if not ja:
            continue
        lost = sorted(set(NUMBER.findall(en)) - set(NUMBER.findall(ja)) - set(tr.removed.get(en, ())))
        lost += sorted(set(URL.findall(en)) - set(URL.findall(ja)))
        if sorted(PLACEHOLDER.findall(en)) != sorted(PLACEHOLDER.findall(ja)):
            lost.append("the link placeholders")
        if lost:
            out.append(f"{en[:70]!r}: the translation lost {lost}")
        added = [b for b in BANNED if b in ja.lower() and b not in en.lower()]
        added += ["dev"] if re.search(r"\bdev\b", ja) else []
        if added:
            out.append(f"{en[:70]!r}: the translation adds {added}")
        if "*" in ja and shown_markers(ja) > shown_markers(en):
            out.append(f"{en[:70]!r}: bold or italics that won't render (fix_emphasis())")
    return out


def extra_lines(tr: Translator) -> list[str]:
    """Figure labels whose translation has more lines than the English: the layout leaves room for the English's."""
    return [f"{en[:70]!r}: {ja.count(chr(10)) + 1} lines where the English has {en.count(chr(10)) + 1}"
            for en in tr.used if (ja := tr.table.get(en)) and ja.count("\n") > en.count("\n")]


def main() -> None:
    """python scripts/report_i18n.py FILE...: every entry of each file checked (problems(); for figure labels also
    extra_lines()). A file is report_ja.json or a flat {English: Japanese} batch (a name with "figures" in it holds
    figure labels). Exits 1 on any problem."""
    import sys
    bad = 0
    for path in sys.argv[1:]:
        d = json.loads(Path(path).read_text())
        parts = {k: d[k] for k in ("text", "figures") if k in d} or {("figures" if "figures" in path else "text"): d}
        for name, table in parts.items():
            tr = Translator(table, d.get("removed_numbers") if name == "text" else None)
            for en in table:
                tr(en)
            found = problems(tr) + (extra_lines(tr) if name == "figures" else [])
            bad += len(found)
            print(f"{path} [{name}]: {len(table)} entries, {len(found)} problems")
            for line in found:
                print("  ", line)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
