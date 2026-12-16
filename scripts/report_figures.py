"""The W&B Report's figures, drawn by W&B itself rather than pasted in as screenshots.

A figure is a list of shapes in its own coordinates (x to the right, y down; 1 unit is about 1 px in a ~1,000 px
wide report panel): boxes, bars, lines, arrowheads, dots and text, one text row per line. Each figure is logged to
W&B as a wandb.Table and drawn by one Vega-Lite spec (spec(), saved in W&B as a custom-chart preset), so the same
shapes render identically in the report and in a local preview (preview(), vl-convert).

Charts are computed from the logged results (numbers()), diagrams are written out below. Colors follow the reference
data-viz palette, validated: in every chart whose series are the models (fig_factory_runs, fig_safe_runs, fig_unseen,
fig_compare, fig_cost), the fine-tuned 27B, gpt-oss-120b and the untrained 27B keep one color each (categorical slots
1-3); "setting off / on" comparisons (glossary, guardrail) use a light/dark step of one hue (ordinal). Other charts
reuse these colors for other things: fig_benchmark's segments are outcomes (safe automation in V31's blue),
and fig_data_sources' bars are data origins (ORIGINS: made by our code in V31, public with human Japanese in BIG, public
in our machine translation in BASE).

Where it fits: build_deck_report.py imports this module. It draws every figure with draw_all(numbers()), saves spec()
as the custom-chart preset, fetches the training run's numbers with training_run() (saved as results/training_run.json)
and shows the training row training_example() picks. numbers() reads the evaluation records run_eval.py wrote to results/
(scripts/pipeline_coreweave.sh runs them; make results downloads them), their lenient re-scores in results/lenient/
(rescore_lenient.py), the grounding re-scores in results/grounded/ (rescore_grounded.py),
business_assumptions.json, prices.json and prices_gpu.json; data_sources(), for
fig_data_sources, reads results/mix_v3_stats.json and the test sets in data/. tests/test_report.py checks the figures
offline: their sizes, colors and shapes, and that every label fits.

Run directly, it only makes a local preview, in two environments (see preview()):
  python scripts/report_figures.py --dump FIGS.json                       # every figure's shapes, from results/
  vlc/bin/python scripts/report_figures.py --render FIGS.json --out DIR   # one PNG per figure
"""
import json
import math
import re
import statistics
from pathlib import Path

from _common import RESULTS, ROOT, read_jsonl

# A figure's table has one row per shape, with these columns. kind picks the spec layer (the mark) that draws the row;
# x, y place it, and x2, y2 end a span (a rectangle's far corner, a line's end); fill, stroke and sw (stroke width)
# style it; text, size, align and weight are for text; shape is an arrowhead's direction; tip is the hover tooltip.
COLUMNS = ["kind", "x", "y", "x2", "y2", "fill", "stroke", "sw", "text", "size", "align", "weight", "shape", "tip"]
# One CSS font-family string (a list breaks Vega's label measurement): Latin sans fonts first, Hiragino Sans for the
# Japanese characters, then the browser's default sans-serif. Names with spaces are quoted: unquoted, "Source Sans 3"
# is not a valid family name (3 is not a CSS identifier), so the browser rejected the whole font, size and weight
# included, and the report drew every label at the canvas default, 10 px and never bold (tests check the quoting).
FONT = '"Source Sans Pro", "Source Sans 3", "Helvetica Neue", Helvetica, Arial, "Hiragino Sans", sans-serif'
# The report's fixed-width panels draw a figure's 1,000 design units 900 px wide (measured), so text is drawn at 0.9
# of its design size, through a plain scale (no expression over the view's size).
TEXT_SCALE = 0.9
# Neutrals: text (INK), secondary text (INK2), faint notes (MUTED), lines and axes (RULE), a light gray for gridlines
# (GRID), white
INK, INK2, MUTED, RULE, GRID, WHITE = "#0b0b0b", "#52514e", "#8a8985", "#c9c8c3", "#e9e8e4", "#ffffff"
V31, BIG, BASE = "#2a78d6", "#eb6834", "#1baf7a"  # fine-tuned 27B (trained on v3.1), gpt-oss-120b, 27B not fine-tuned
# Claude Haiku 5.5: magenta. Under simulated color blindness its closest of the three above is ΔE 10 apart (OKLab × 100),
# wider than their own closest pair (9.2)
HAIKU = "#c2449a"
OFF, ON = "#86b6ef", "#1c5cab"  # one model with a setting off / on (ordinal pair)
WRONG, ESCALATED = "#e34948", "#d6d5d0"  # red: a wrong answer (or a sample that disagrees); gray: escalated
# Diagram colors: light panels (columns, shaded rows), card outlines, the highlighted card (V31's blue), dark tiles and
# headers, light text on blue or navy
PANEL, EDGE, HILITE, NAVY, PALE = "#f1f5fc", "#b7d3f6", "#2a78d6", "#1d2733", "#cde2fb"
SKY, ODD = "#7fd3f7", "#fdecec"  # numbers on dark tiles; a sample that disagrees
# Every color a figure may use. The spec maps colors through this list one to one (no "scale": null, which the
# report renderer doesn't honor), so a color outside it would be remapped: tests check that none is.
PALETTE = sorted({INK, INK2, MUTED, RULE, GRID, WHITE, V31, BIG, BASE, HAIKU, OFF, ON, WRONG, ESCALATED, PANEL, EDGE, HILITE,
                  NAVY, PALE, SKY, ODD, "transparent"})
# Every point shape a figure may use (dots and arrowheads), mapped one to one like PALETTE
SHAPES = ["circle", "triangle-down", "triangle-left", "triangle-right", "triangle-up"]
N31, NBIG, NBASE = "fine-tuned 27B", "gpt-oss-120b", "27B, not fine-tuned"  # the models' names in legends and labels
NHAIKU = "Claude Haiku 5.5"
TRAINING_DATA = "sft-mix-v3.1"  # the fine-tuned model's training data (W&B Artifact)
# The fine-tuned model's training run (CoreWeave Serverless SFT, Dec 10, 2026): the report's one training run. Its run
# ID is its name; it logs one row per step under sft/* (x axis sft/gradient_step) and its LoRA as this Artifact.
TRAINING_RUN = "ja-sql-qwen38-27b"
TRAINING_LORA = "ja-sql-qwen38-27b:v1"  # alias step1: the end of the epoch
# The results the report compares (run_eval.py names; _t0.._t2 = runs 1-3), every model served by W&B Inference with
# the same harness (scripts/pipeline_coreweave.sh, Dec 12, 2026): the fine-tuned 27B, the same 27B untrained,
# gpt-oss-120b with and without the glossary, and the untrained 27B with thinking on (one run)
FT_RUNS, BIG_RUNS, BASE_RUNS = "sft-qwen38-27b-glossary-n3", "gpt-oss-120b-glossary-n3", "qwen3.8-27b-glossary-n3"
BIG0_RUNS, THINK_RUNS = "gpt-oss-120b-n3", "qwen3.8-27b-think-glossary-n3"
# Claude Haiku 5.5, each sample a headless Claude Code session with the same prompt, glossary, tools and scorers
# (scripts/pipeline_claude_code.sh, Dec 12, 2026). It adds columns to most answers, so on the factory test it is scored
# with the answer contained (results/lenient/, rescore_lenient.py); gpt-oss-120b + glossary and the fine-tuned 27B score
# the same under both rules, run by run (build_deck_report.check() verifies it)
HAIKU_RUNS, HAIKU0_RUNS = "claude-haiku-5-5-glossary-n3", "claude-haiku-5-5-n3"  # with and without the glossary
HAIKU_NOTE = "Claude Haiku 5.5: answer contained (it adds columns)"  # the charts that score it so say it


def tw(s: str, size: float) -> float:
    """Approximate rendered width of one line of text (Japanese characters are a full em).

    Each character counts a typical sans-font width, in ems, times the font size. It is close enough to space legends
    and size boxes; tests/test_report.py measures the labels with real font metrics."""
    w = 0.0
    for ch in s:
        if ord(ch) > 0x2E80:  # U+2E80 and above: CJK radicals, kana, kanji and full-width forms
            w += 1.0
        elif ch == " ":
            w += 0.27
        elif ch.isupper() or ch in "mwMW%@":  # wide glyphs
            w += 0.64
        elif ch in "il.,:;'|!()[]":  # narrow glyphs
            w += 0.27
        else:
            w += 0.53
    return w * size


# The labels' language: None draws every label as written; build_deck_report.py --lang ja sets a report_i18n.Translator,
# so the Japanese report's figures are the same shapes with Japanese labels (report_ja.json, "figures")
LABELS = None


def L(s: str) -> str:
    """A label in the report's language (LABELS); as written in English."""
    return LABELS(s) if LABELS else s


class Fig:
    """One figure: a w × h canvas in design units and its shapes, one table row each (COLUMNS).

    The methods below add shapes; table() hands the rows to wandb.Table. Shapes stack by kind, not in call order:
    boxes at the bottom, then bars, segments, lines, arrowheads, dots, and text on top (spec()'s layer order). Shapes
    of one kind draw in call order."""

    def __init__(self, w: float, h: float):
        self.w, self.h = w, h
        self.rows: list[dict] = []
        # Two invisible frame points at opposite corners: they fix the scales' domains (the data's extent) at [0, w]
        # and [0, h], so the spec places every figure the same way, whatever shapes it holds
        self._add("frame", 0, 0)
        self._add("frame", w, h)

    def _add(self, kind, x, y, x2=None, y2=None, fill="transparent", stroke="transparent", sw=0.0, text="",
             size=0.0, align="left", weight="normal", shape="", tip=""):
        """Append one shape as a full row: unused columns get a neutral value (transparent, 0, empty), x2 and y2
        default to x and y, and coordinates are rounded to 0.01 unit."""
        self.rows.append({"kind": kind, "x": round(float(x), 2), "y": round(float(y), 2),
                          "x2": round(float(x if x2 is None else x2), 2), "y2": round(float(y if y2 is None else y2), 2),
                          "fill": fill, "stroke": stroke, "sw": float(sw), "text": text, "size": float(size),
                          "align": align, "weight": weight, "shape": shape, "tip": tip})

    def box(self, x, y, x2, y2, fill, stroke="transparent", sw=0.0):
        """Rectangle with rounded corners (radius 8) and an optional outline: panels, cards and tiles."""
        self._add("box", x, y, x2, y2, fill, stroke, sw)

    def bar(self, x, y, x2, y2, fill, tip=""):  # vertical bar from y (top) to y2 (baseline), top corners rounded
        self._add("bar", x, y, x2, y2, fill, tip=tip)

    def seg(self, x, y, x2, y2, fill, tip=""):  # square-cornered rectangle (stacked segments, legend swatches)
        self._add("seg", x, y, x2, y2, fill, tip=tip)

    def line(self, x, y, x2, y2, color=RULE, width=1.0, dash=False):
        """Straight line from (x, y) to (x2, y2). A dashed one is kind "dash": the spec draws it in a layer of its own,
        whose mark sets the dash pattern."""
        self._add("dash" if dash else "line", x, y, x2, y2, stroke=color, sw=width)

    def head(self, x, y, direction, color=INK2, size=70):
        """Arrowhead: a filled triangle centered on (x, y) pointing up, down, left or right; size is its area in
        square px (Vega-Lite's size for points)."""
        self._add("head", x, y, fill=color, size=size, shape=f"triangle-{direction}")

    def dot(self, x, y, color, size=60, tip=""):
        """Filled circle with a white outline; size is its area in square px."""
        self._add("dot", x, y, fill=color, size=size, tip=tip)

    def text(self, x, y, s, size=13.0, color=INK, align="left", weight="normal", lh=None, raw=False):
        """Text centered vertically on y; a multi-line string becomes one row per line, lh apart.

        A row per line lets the layout set the line spacing exactly. The text's color goes in the fill column. raw:
        s is already in the report's language (a table's cells, translated by the report), so it is drawn as given."""
        lh = lh or round(size * 1.32, 1)  # default line height: 1.32 × the font size
        for i, line in enumerate((str(s) if raw else L(str(s))).split("\n")):  # L(): the label in the report's language
            self._add("text", x, y + i * lh, fill=color, text=line, size=size, align=align, weight=weight)

    def arrow(self, pts, color=INK2, width=1.4):
        """A polyline through pts (horizontal and vertical segments) with a head at the last point."""
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            self.line(x1, y1, x2, y2, color, width)
        # the head points along the last segment; y grows downward, so a larger y is "down"
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        d = ("right" if x2 > x1 else "left") if abs(x2 - x1) >= abs(y2 - y1) else ("down" if y2 > y1 else "up")
        self.head(x2, y2, d, color)

    def table(self) -> list[list]:
        """The rows as lists in COLUMNS order: the data of the figure's wandb.Table."""
        return [[r[c] for c in COLUMNS] for r in self.rows]


# ---------- building blocks ----------
# Reusable pieces the figures are made of. Each takes the Fig and a position in design units and adds rows to it.

# Japanese line-break rules for wrap(): a line never starts with closing punctuation or a small kana, nor ends with
# opening punctuation
NO_START = set("、。，．・：；？！）」』】〕〉》］｝ー〜…ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ%),.:;!?]}")
NO_END = set("（「『【〔〈《［｛([{")


def wrap(s: str, width: float, size: float) -> list[str]:
    """s as lines no wider than width at this font size (measured with tw()). Breaks at spaces and, in Japanese
    text, between any two characters; in English text a Japanese name stays in one piece (unless it alone is too wide).
    Never inside a word or number; closing punctuation stays with what it closes, opening punctuation with what it
    opens."""
    english = sum(c.isascii() and c.isalpha() for c in s) > sum(ord(c) >= 0x2E80 for c in s)
    # a word (a run of narrow characters), a run of wide characters in English text or one in Japanese text, a space
    tokens = re.findall(r"[^\s\u2e80-\uffff]+|[\u2e80-\uffff]" + ("+" if english else "") + r"|\s+", s)
    tokens = [c for t in tokens for c in (t if len(t) > 1 and ord(t[0]) >= 0x2E80 and tw(t, size) > width else [t])]
    glued: list[str] = []
    for t in tokens:
        if glued and not t.isspace() and not glued[-1].isspace() and (t[0] in NO_START or glued[-1][-1] in NO_END):
            glued[-1] += t
        else:
            glued.append(t)
    lines, cur = [], ""
    for t in glued:
        if t.isspace():
            cur += " " if cur else ""
        elif cur.strip() and tw(cur + t, size) > width:
            lines.append(cur.rstrip())
            cur = t
        else:
            cur += t
    return lines + [cur.rstrip()] if cur.strip() else lines


def fig_table(columns: list[str], rows: list[list[str]], widths: tuple, *, right: tuple = (), size: float = 14.5) -> Fig:
    """A table drawn as a figure, for the report's tables (W&B's table panel showed no rows): a dark header row, then
    one band per row, light and white in turn; each cell is a rectangle of its own with its text wrapped to fit
    (wrap()). The cells come in the report's language, so they're drawn as given (raw). widths are the columns' design
    units (1,000 in all); right, the columns aligned right (numbers). The height follows the rows' lines."""
    assert abs(sum(widths) - 1000) < 0.01 and all(len(r) == len(columns) for r in rows), (widths, columns)
    pad, vpad, gap = 12, 10, 2  # text inset from the cell's sides; above and below the lines; white between cells
    lh = round(size * 1.4, 1)
    # wrapped 12% short of the cell: tw() is an estimate, and the report's font runs wider than it on some labels
    cells = [[wrap(c, (w - 2 * pad) / 1.12, size) or [""] for c, w in zip(r, widths)] for r in [columns, *rows]]
    heights = [max(len(c) for c in r) * lh + 2 * vpad for r in cells]
    f = Fig(1000, math.ceil(sum(heights)))
    y = 0.0
    for i, (r, h) in enumerate(zip(cells, heights)):
        fill, color, weight = (NAVY, WHITE, "bold") if i == 0 else (PANEL if i % 2 else WHITE, INK, "normal")
        x = 0.0
        for j, (lines, w) in enumerate(zip(r, widths)):
            f.seg(x + (gap / 2 if j else 0), y + (gap / 2 if i else 0), x + w - (gap / 2 if j < len(r) - 1 else 0),
                  y + h - gap / 2, fill)
            f.text(x + w - pad if j in right else x + pad, y + vpad + lh / 2, "\n".join(lines), size=size,
                   color=color, align="right" if j in right else "left", weight=weight, lh=lh, raw=True)
            x += w
        y += h
    return f


def legend(f: Fig, x, y, items, size=12.5):
    """A row of 12-unit color swatches with their labels, left to right from (x, y)."""
    for label, color in items:
        label = L(label)  # translated before it is measured
        f.seg(x, y - 6, x + 12, y + 6, color)
        f.text(x + 18, y, label, size=size, color=INK2)
        x += 18 + tw(label, size) + 22  # past the swatch and its gap (18), the label, then 22 units to the next item


def vbars(f: Fig, x, y, w, h, cats, series, val, fmt, *, title=None, vmax=None, show_legend=True):
    """Grouped vertical bars: cats along x, series [(name, color)] side by side, value labels on top.

    val maps (category, series name) to a value (None or missing: no bar); fmt formats the value labels and tooltips.
    The chart fills the w × h area at (x, y): the title and legend at the top, category labels under the baseline."""
    top = y  # the plot area's top, moved down past the title, the legend and the value labels
    if title:
        f.text(x, top + 9, title, size=14, weight="bold")
        top += 28
    if show_legend:
        legend(f, x, top + 8, series)
        top += 26
    top += 20  # room for the value labels
    base = y + h - (36 if any("\n" in c for c in cats) else 22)  # baseline: room below for one- or two-line labels
    vals = [v for v in val.values() if v is not None]
    vmax = vmax or max(vals) * 1.05  # the value drawn at full height: 5% above the largest unless given (100 for %)
    n, gw = len(series), w / len(cats)  # bars per group; each category's slot width
    bw = min(58.0, (gw * 0.74 - 2 * (n - 1)) / n)  # a group fills 74% of its slot, bars 2 apart, at most 58 wide
    for i, c in enumerate(cats):
        cx = x + gw * (i + 0.5)  # the slot's center
        x0 = cx - (n * bw + 2 * (n - 1)) / 2  # the group's left edge, so the group is centered in its slot
        for j, (name, color) in enumerate(series):
            v = val.get((c, name))
            if v is None:
                continue
            bx, bh = x0 + j * (bw + 2), (base - top) * v / vmax
            # chr(10) is a newline: a backslash can't appear inside an f-string expression before Python 3.12
            f.bar(bx, base - bh, bx + bw, base, color, tip=f"{L(name)} · {L(c).replace(chr(10), ' ')}: {L(fmt(v))}")
            f.text(bx + bw / 2, base - bh - 9, fmt(v), size=12 if n < 4 else 11, align="center")  # 4+ bars: smaller
        f.text(cx, base + 13, c, size=12.5, color=INK2, align="center")
    f.line(x, base, x + w, base, RULE, 1)


def hbars(f: Fig, x, y, w, labels, values, colors, fmt, *, title=None, label_w=0, row_h=30, vmax=None, texts=None):
    """One horizontal bar per label (labels drawn only when label_w > 0), value at the bar's end: fmt(value), or the
    matching entry of texts when given (a value with a note, such as "830 (166 × 5)")."""
    top = y
    if title:
        f.text(x, top + 9, title, size=13.5, weight="bold")
        top += 28
    vmax = vmax or max(values) * 1.18  # 18% headroom: room for the value label after the longest bar
    texts = texts or [fmt(v) for v in values]
    for i, (lab, v, c, t) in enumerate(zip(labels, values, colors, texts)):
        cy = top + i * row_h + row_h / 2  # the row's vertical center
        if label_w:
            f.text(x + label_w - 12, cy, lab, size=12.5, color=INK2, align="right")
        bx = x + label_w  # bars start after the label column
        bl = (w - label_w) * v / vmax
        # the bar is 64% of the row's height, and at least 1.5 units long so a zero still shows
        f.seg(bx, cy - row_h * 0.32, bx + max(bl, 1.5), cy + row_h * 0.32, c, tip=f"{L(lab)}: {L(t)}")
        f.text(bx + bl + 6, cy, t, size=12, align="left")
    f.line(x + label_w, top, x + label_w, top + len(labels) * row_h, RULE, 1)  # the axis the bars start from


def tile(f: Fig, x, y, w, h, big, caption, fill, big_color, cap_color=WHITE):
    """A filled box with a big number at 42% of its height and a caption at 74%."""
    f.box(x, y, x + w, y + h, fill)
    f.text(x + w / 2, y + h * 0.42, big, size=30, weight="bold", color=big_color, align="center")
    f.text(x + w / 2, y + h * 0.74, caption, size=12.5, color=cap_color, align="center")


def column(f: Fig, x, y, w, h, title, subtitle=""):
    """A diagram column: a light panel with a bold title and an optional subtitle; cards go on top of it."""
    f.box(x, y, x + w, y + h, PANEL)
    f.text(x + 14, y + 20, title, size=15, weight="bold")
    if subtitle:
        f.text(x + 14, y + 40, subtitle, size=11.5, color=INK2)


def card(f: Fig, x, y, w, h, title, body, hilite=False):
    """A component box: white with a blue outline, a bold blue title and gray body text. hilite inverts it (blue fill,
    white text) to mark the key component."""
    f.box(x, y, x + w, y + h, HILITE if hilite else WHITE, HILITE if hilite else EDGE, 1.2)
    f.text(x + 12, y + 18, title, size=13.5, weight="bold", color=WHITE if hilite else ON)
    if body:
        f.text(x + 12, y + 39, body, size=12, color=WHITE if hilite else INK2, lh=16.5)


def flowbox(f: Fig, x, y, w, h, title, body=""):
    """A step in a flow: a card() that is never highlighted."""
    f.box(x, y, x + w, y + h, WHITE, EDGE, 1.2)
    f.text(x + 12, y + 18, title, size=13.5, weight="bold", color=ON)
    if body:
        f.text(x + 12, y + 40, body, size=12, color=INK2, lh=16.5)


# ---------- diagrams ----------
# Hand-placed layouts on the 1,000-unit-wide canvas; each returns a Fig of the size registered in SIZES.

def fig_training() -> Fig:
    """The training job on CoreWeave Serverless SFT (scripts/train_sft_serverless.py), where its outputs go, and how the
    LoRA is evaluated: W&B Inference serves it by its artifact name to the agent running on the Mac."""
    f = Fig(1000, 590)
    column(f, 0, 0, 268, 450, "Our side", "the Mac submits and evaluates")
    column(f, 286, 0, 400, 450, "CoreWeave Serverless", "training and inference APIs · it runs the GPUs")
    column(f, 704, 0, 296, 450, "CoreWeave Forge (W&B)", "Artifacts, runs and evaluations, linked by lineage")
    a, aw, b, bw, c, cw = 12, 244, 298, 376, 716, 272  # each column's card x (12 inside it) and card width (24 less)
    card(f, a, 58, aw, 114, "① train_sft_serverless.py",
         "ART's ServerlessBackend:\nregisters ja-sql-qwen38-27b on\nQwen3.8-27B, uploads the data,\nstarts the SFT job")
    card(f, a, 186, aw, 114, "Nothing to provision",
         "no GPU, drivers or serving\nstack to set up: training and\ninference are API calls; the job\n"
         "runs on while the laptop sleeps")
    card(f, a, 314, aw, 112, "⑥ evaluate",
         "run_eval.py on the Mac: the\nagent, its tools and SQLite;\nfactory test and probe × 3,\n"
         "three unseen databases")
    card(f, b, 58, bw, 230, "③ the SFT job: the training run",
         "base: Qwen3.8-27B in bf16, frozen\nLoRA rank 8 (alpha 32) on 10 projection types:\n"
         "attention, linear attention and the MLP\n1 epoch · batch 4 · 3,984 steps\n"
         "peak learning rate 2e-4, 10% warm-up, cosine\nloss on every assistant turn\n"
         "one GPU (141 GB), chosen by the service\nresume checkpoints every 500 steps\n"
         "every step to the W&B run: loss, learning\nrate, grad norm, tokens, tokens/s, memory", hilite=True)
    flowbox(f, b, 304, bw, 66, "⑤ W&B Inference",
            "serves the LoRA by its artifact name, per token:\nnothing to deploy")
    card(f, c, 58, cw, 80, "② Artifact: sft-mix-v3.1", "15,933 conversations, the 42\ntargeted examples included")
    card(f, c, 152, cw, 96, f"W&B run: {TRAINING_RUN}",
         "config: base, batch, lr, schedule, git\nper step: loss, lr, grad norm, tokens,\ntokens/s, peak memory · GPU metrics")
    card(f, c, 262, cw, 62, "④ Artifact: the LoRA (model)", "ja-sql-qwen38-27b:step1")
    card(f, c, 338, cw, 88, "⑦ Weave evaluations + results",
         "every score; each evaluation run lists\nthe LoRA and its test set as inputs")
    f.arrow([(a + aw, 100), (b - 1, 100)])  # ① → ③: the Mac submits the job
    f.arrow([(c, 98), (b + bw + 1, 98)], HILITE, 1.8)  # ② → ③: the job reads the training data (lineage)
    f.arrow([(b + bw, 200), (c - 1, 200)])  # ③ → the W&B run: every step logged
    f.arrow([(b + bw, 276), (c - 1, 276)])  # ③ → ④: the LoRA saved as an Artifact
    # ④ → ⑤: W&B Inference loads the LoRA by name; ⑤ → ⑥: the agent on the Mac calls it; ⑥ → ⑦ crosses below ⑤
    f.arrow([(c, 316), (695, 316), (695, 337), (b + bw + 1, 337)])
    f.arrow([(b, 337), (a + aw + 1, 337)])
    f.arrow([(a + aw, 404), (c - 1, 404)])
    f.text(b + bw / 2, 391, "evaluations: scores and traces", size=11.5, color=MUTED, align="center")  # ⑥ → ⑦'s label
    f.box(0, 466, 1000, 582, WHITE, EDGE, 1.2)  # the caption box: steps ① to ⑦ in words
    f.text(14, 486, "How the training job runs", size=13.5, weight="bold", color=ON)
    f.text(14, 509, "① the Mac registers the model and submits the job → ② the job reads sft-mix-v3.1 (lineage) → ③ "
           "CoreWeave trains the LoRA on one GPU,\nlogging every step to the W&B run → ④ the LoRA is saved as a model "
           "Artifact → ⑤ W&B Inference serves it by that name →\n⑥ run_eval.py on the Mac evaluates it → ⑦ the "
           "evaluations land in Weave, each listing the LoRA and its test set as inputs.", size=12.5, color=INK2,
           lh=19)
    return f


def fig_agreement() -> Fig:
    """The 3-sample vote by example: all three samples return 842, so the answer goes out; one returns 907, so the
    question goes to an analyst (the odd sample in red)."""
    f = Fig(1000, 150)
    rows = [("all 3 agree", ["842", "842", "842"], "answer", HILITE, WHITE),
            ("they disagree", ["842", "907", "842"], "「担当者に確認します」 (hand to an analyst)", ESCALATED, INK)]
    for i, (label, vals, outcome, fill, ink) in enumerate(rows):
        y = 14 + i * 68  # two rows of 44-unit boxes, 68 apart
        f.text(0, y + 22, label, size=14, weight="bold")
        for j, v in enumerate(vals):
            x = 150 + j * 92  # three 80-wide sample boxes after the row's label
            odd = v != vals[0]  # a sample that differs from the first
            f.box(x, y, x + 80, y + 44, ODD if odd else WHITE, WRONG if odd else EDGE, 1.4)
            f.text(x + 40, y + 22, v, size=16, weight="bold", align="center", color=WRONG if odd else INK)
        f.arrow([(434, y + 22), (488, y + 22)])  # from the samples to the outcome
        f.box(494, y, 494 + 22 + 1.2 * tw(L(outcome), 14), y + 44, fill)  # tw() underestimates bold text
        f.text(505, y + 22, outcome, size=14, weight="bold", color=ink)
    return f


def fig_guardrail() -> Fig:
    """The failure the guardrail catches, in four steps (3 samples agree on the wrong 年度 range, so confidence can't
    stop it), then a table of the date range each way of naming a period requires the SQL to cover."""
    f = Fig(1000, 372)
    steps = [("The question", "「2025年度の不良数は？」\n2025年度 = April 2025 to March 2026", WHITE, EDGE, ON, INK2),
             ("All 3 samples agree", "BETWEEN '2025-01-01'\n    AND '2025-12-31'\nconfidence 1.0: it would go out", WHITE, EDGE,
              ON, INK2),
             ("The 年度 guardrail", "expects 2025-04-01 → 2026-03-31\nthe SQL's range doesn't match", WHITE, EDGE, ON, INK2),
             ("Mismatch → escalate", "the answer goes to an analyst,\nwith the reason", HILITE, HILITE, WHITE, WHITE)]
    for i, (t, body, fill, stroke, tc, bc) in enumerate(steps):
        x = i * 254  # four 238-wide boxes, 16 apart; the arrows sit in the gaps at mid-height (y = 49)
        f.box(x, 0, x + 238, 98, fill, stroke, 1.2)
        f.text(x + 12, 20, t, size=13.5, weight="bold", color=tc)
        f.text(x + 12, 44, body, size=12, color=bc, lh=17)
        if i < 3:
            f.arrow([(x + 238, 49), (x + 253, 49)])
    f.text(0, 132, "What the guardrail expects", size=14, weight="bold")
    rows = [("2025年度", "2025-04-01 → 2026-03-31"), ("2025年度上期 / 下期", "2025-04-01 → 09-30 / 2025-10-01 → 2026-03-31"),
            ("2025年度第4四半期", "2026-01-01 → 2026-03-31"), ("令和7年6月", "2025-06-01 → 2025-06-30"),
            ("2025年 (no 年度)", "2025-01-01 → 2025-12-31")]
    top, rh = 152, 34  # the table: its top and the row height; text columns at x = 16 and 316
    f.seg(0, top, 1000, top + rh, NAVY)  # the header row
    f.text(16, top + rh / 2, "The question says", size=12.5, weight="bold", color=WHITE)
    f.text(316, top + rh / 2, "The SQL must cover", size=12.5, weight="bold", color=WHITE)
    for i, (q, r) in enumerate(rows):
        y = top + rh * (i + 1)
        f.seg(0, y, 1000, y + rh, PANEL if i % 2 == 0 else WHITE)  # alternate row shading
        f.text(16, y + rh / 2, q, size=13.5)
        f.text(316, y + rh / 2, r, size=13.5)
    f.line(0, top + rh * 6, 1000, top + rh * 6, EDGE, 1)  # a rule under the last of the 5 rows
    return f


# ---------- charts (numbers from the logged results) ----------
# Each takes d = numbers(). Percentages use a fixed 0-100 scale (vmax=100), so a bar's length always means one share.

def pct(v: float) -> str:
    return f"{v:.1f}%"


def wall(seconds: float) -> str:
    """Seconds as "1 h 43 min"."""
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m:02d} min"


def fig_training_run(r: dict | None) -> Fig:
    """The training run's headline numbers, from its per-step history (training_run())."""
    f = Fig(1000, 180)
    if not r:  # no results/training_run.json yet (publishing fetches it, with W&B access): a placeholder line
        f.text(500, 90, "the training run: not fetched (run with W&B access)", size=13, color=MUTED, align="center")
        return f
    tiles = [(f"{r['steps']:,}", "training steps", f"1 epoch · {wall(r['wall_s'])} on one GPU"),
             (f"{r['loss_start']:.3f} → {r['loss_end']:.3f}", "training loss", "first 10 → last 100 steps"),
             (f"{r['tokens_s']:,.0f}", "tokens/s", f"median · {r['tokens'] / 1e6:.1f}M tokens in all"),
             (f"{r['peak_mem_gib']:.1f} GiB", "peak memory",
              f"GPU {r['gpu_util']:.0f}% busy (median)" if r.get("gpu_util") is not None else "max over the steps")]
    for i, (big, cap, sub) in enumerate(tiles):
        x = i * 255  # four 235-wide tiles, 20 apart
        f.box(x, 0, x + 235, 170, NAVY)
        # text centered on the tile (x + 117.5); a number over 9 characters (the loss pair) in smaller type to fit
        f.text(x + 117.5, 56, big, size=34 if len(big) <= 9 else 27, weight="bold", color=SKY, align="center")
        f.text(x + 117.5, 106, cap, size=16, weight="bold", color=WHITE, align="center")
        f.text(x + 117.5, 136, sub, size=13.5, color=PALE, align="center")
    return f


def fig_benchmark(d: dict) -> Fig:
    """The benchmark: one stacked bar per configuration that splits all questions into safe automation, wrong and
    escalated (they add up to 100%), means of runs with the guardrail on. A row's note (Claude Haiku 5.5's scoring rule)
    follows its wrong share under the bar."""
    f = Fig(1000, 376)
    segs = [("safe automation", V31), ("wrong", WRONG), ("escalated to an analyst", ESCALATED)]
    legend(f, 236, 10, segs)
    label_w, top, rh = 236, 36, 54  # the label column's width, the first row's top, the row height
    for i, (name, m) in enumerate(d["benchmark"]):
        y = top + i * rh
        f.text(label_w - 14, y + rh / 2 - 6, name, size=13, align="right")
        x = label_w
        for (seg, color), v in zip(segs, (m["auto"], m["wrong"], m["esc"])):
            sw = (1000 - label_w) * v / 100  # the segment's width: its share of the 764-unit track
            if sw > 0:
                # 2 units short of the next segment, for a gap; at least 1 unit wide
                f.seg(x, y + 6, x + max(sw - 2, 1), y + rh - 18, color, tip=f"{L(name)} · {L(seg)}: {pct(v)}")
                if sw > 60:  # a value label only where it fits inside the segment
                    f.text(x + 10, y + rh / 2 - 6, pct(v), size=13, weight="bold",
                           color=WHITE if color == V31 else INK)
            x += sw
        # the wrong share under every bar: its segment is usually too thin to read
        note = f" · {m['note']}" if m.get("note") else ""
        f.text(label_w + 2, y + rh - 8, f"wrong {pct(m['wrong'])}{note}", size=11, color=MUTED)
    return f


def fig_factory_runs(d: dict) -> Fig:
    """Execution accuracy per factory run, and the mean, for the fine-tuned 27B, gpt-oss-120b and Claude Haiku 5.5."""
    f = Fig(1000, 300)
    cats = ["run 1", "run 2", "run 3", "mean"]
    series = [(N31, V31), (NBIG, BIG), (NHAIKU, HAIKU)]
    val = {}
    for name, key in ((N31, "v31"), (NBIG, "big"), (NHAIKU, "haiku")):
        runs = d["acc_runs"][key]
        for c, v in zip(cats, runs + [sum(runs) / 3]):  # runs 1-3, then their mean
            val[(c, name)] = v
    vbars(f, 0, 0, 1000, 300, cats, series, val, pct, vmax=100,
          title="Factory test: execution accuracy (117 questions per run)")
    f.text(1000, 36, HAIKU_NOTE, size=12, color=MUTED, align="right")  # on the legend's row, right-aligned
    return f


def fig_unseen(d: dict) -> Fig:
    """Lenient accuracy of the four models on the three databases never seen in training (one run each)."""
    f = Fig(1000, 320)
    cats = ["Manufacturing (560)", "Spider (981)", "BIRD (1,480)"]  # with each test set's question count
    keys = ["manufacturing_ja", "spider_dev_ja", "bird_dev_ja"]
    series = [(NBASE, BASE), (N31, V31), (NBIG, BIG), (NHAIKU, HAIKU)]
    # (category, model name) → accuracy; the names pair with numbers()'s keys base, v31, big, haiku in series order
    val = {(c, name): d["unseen"][k][m] for c, k in zip(cats, keys) for name, m in zip(
        [s[0] for s in series], ("base", "v31", "big", "haiku"))}
    vbars(f, 0, 0, 1000, 320, cats, series, val, pct, vmax=100,
          title="Lenient execution accuracy on databases never seen in training (all with the glossary)")
    return f


def fig_compare(d: dict) -> Fig:
    """The fine-tuned 27B, gpt-oss-120b and Claude Haiku 5.5 as Weave's evaluation comparison page shows them, run 1 on
    the factory test and Spider dev, under one legend: execution accuracy across the top, with exact columns (Weave's
    score) and with the answer contained, then three small charts (answers grounded, tokens and seconds a question)."""
    f = Fig(1000, 480)
    series = [(N31, V31), (NBIG, BIG), (NHAIKU, HAIKU)]
    c, names = d["compare"], ((N31, "v31"), (NBIG, "big"), (NHAIKU, "haiku"))
    legend(f, 0, 10, series)
    f.text(1000, 10, "Run 1 of each model, glossary on", size=12, color=MUTED, align="right")
    # (category, test, measure): accuracy under both rules on both tests
    acc = (("Factory test\nexact columns", "factory", "acc"), ("Factory test\nanswer contained", "factory", "acc_contained"),
           ("Spider test\nexact columns", "spider", "acc"), ("Spider test\nanswer contained", "spider", "acc_contained"))
    accuracy = {(cat, name): c[test][key][m] for cat, test, m in acc for name, key in names}
    vbars(f, 0, 34, 1000, 210, [cat for cat, _, _ in acc], series, accuracy, pct, vmax=100,
          title="Execution accuracy", show_legend=False)
    tests = (("Factory test\n117 questions", "factory"), ("Spider test\n981 questions", "spider"))
    cats = [cat for cat, _ in tests]
    small = (("grounded", "Answers grounded", pct, 100), ("tokens", "Tokens a question (3 samples)",
                                                          lambda v: f"{v / 1000:.1f}k", None),
             ("seconds", "Seconds a question", lambda v: f"{v:.1f} s", None))
    # the grounded chart is the widest: its labels (100.0%) are the longest; then two 280 wide, 20 apart
    for (measure, title, fmt, vmax), (x, w) in zip(small, ((0, 400), (420, 280), (720, 280))):
        val = {(cat, name): c[test][key][measure] for cat, test in tests for name, key in names}
        vbars(f, x, 270, w, 210, cats, series, val, fmt, title=title, vmax=vmax, show_legend=False)
    return f


def fig_safe_runs(d: dict) -> Fig:
    """Safe automation per factory run (answered automatically and correctly at the 1% wrong limit), the three models."""
    f = Fig(1000, 290)
    cats = ["run 1", "run 2", "run 3"]
    series = [(N31, V31), (NBIG, BIG), (NHAIKU, HAIKU)]
    val = {(c, name): d["safe_runs"][key][i] for i, c in enumerate(cats)
           for name, key in ((N31, "v31"), (NBIG, "big"), (NHAIKU, "haiku"))}
    vbars(f, 0, 0, 1000, 290, cats, series, val, pct, vmax=100,
          title="Answered automatically and correctly, at most 1% wrong (factory test, 117 questions)")
    f.text(1000, 36, HAIKU_NOTE, size=12, color=MUTED, align="right")
    return f


def p_text(p: float) -> str:
    """A p value as the report's text writes it: p < 0.0001, else one significant digit below 0.01 (p = 0.0003), else
    two decimals (p = 0.58)."""
    if p < 0.0001:
        return "p < 0.0001"
    return f"p = {p:.{-math.floor(math.log10(p))}f}" if p < 0.01 else f"p = {p:.2f}"


def fig_glossary(d: dict) -> Fig:
    """The glossary's effect, each model's first run without and with it: gpt-oss-120b (top) and Claude Haiku 5.5
    (below, scored with the answer contained). Per row: accuracy per question category (left), and two tiles, overall
    accuracy (with the paired test's p) and safe automation."""
    f = Fig(1000, 520)
    cats = ["年度\n(fiscal yr)", "四半期\n(quarter)", "上期/下期\n(half yr)", "令和\n(era)", "calendar\nyear", "rate",
            "top-3"]
    keys = ["fiscal_year", "quarter", "half_year", "reiwa", "calendar_year", "rate", "topk"]
    series = [("no glossary", OFF), ("with the glossary", ON)]
    rows = (("big", f"{NBIG} accuracy by category (exact columns, first run of each)"),
            ("haiku", f"{NHAIKU} accuracy by category (answer contained, first run of each)"))
    for i, (key, title) in enumerate(rows):  # a row 250 tall, 20 apart
        g, y = d["glossary"][key], i * 270
        val = {(c, s): g["by_category"][s][k] for c, k in zip(cats, keys) for s, _ in series}
        vbars(f, 0, y, 690, 250, cats, series, val, lambda v: f"{v:.0f}%", vmax=100, title=title)
        gain = g["acc"][1] - g["acc"][0]
        # the tiles right of the bars (x = 724, 276 wide)
        tile(f, 724, y + 16, 276, 104, f"{g['acc'][0]:.1f}% → {g['acc'][1]:.1f}%",
             f"overall accuracy ({gain:+.1f} points)\n{p_text(g['p'])}", NAVY, SKY)
        tile(f, 724, y + 134, 276, 104, f"{g['safe'][0]:.1f}% → {g['safe'][1]:.1f}%", "safe automation (guardrail on)",
             HILITE, WHITE)
    return f


def fig_guard_effect(d: dict) -> Fig:
    """What the guardrail adds. Left: safe automation at the 1% limit with confidence only and with the guardrail,
    for five configurations (Claude Haiku 5.5's with the answer contained). Right, over the runs that meet the limit: the answers confidence alone would send out
    that the guardrail blocked, wrong (prevented) or right (false alarms), and the wrong ones it let through (missed:
    an error other than the period)."""
    f = Fig(1000, 300)
    cats = ["gpt-oss-120b\nno glossary", "gpt-oss-120b\n+ glossary", "fine-tuned 27B\n+ glossary",
            "Claude Haiku 5.5\nno glossary", "Claude Haiku 5.5\n+ glossary"]
    keys = ["big0", "big", "v31", "haiku0", "haiku"]
    series = [("confidence only", OFF), ("+ the guardrail", ON)]
    val = {(c, s): d["guard"]["auto"][k][i] for c, k in zip(cats, keys) for i, (s, _) in enumerate(series)}
    vbars(f, 0, 0, 600, 300, cats, series, val, pct, vmax=100, title="Safe automation at the 1% wrong limit")
    e = d["guard"]["effect"]
    labels = ["prevented", "false alarms", "missed\n(other cause)"]
    val2 = {(c, "answers"): e[k] for c, k in zip(labels, ("prevented", "false_alarms", "missed"))}
    # counts, not %: 25% headroom over the largest; "or 1" keeps the scale valid when every count is 0
    vbars(f, 650, 0, 350, 300, labels, [("answers", ON)], val2, lambda v: f"{v:.0f}",
          vmax=max(e.values()) * 1.25 or 1, show_legend=False, title="Agreed answers the guardrail blocked")
    return f


def fig_cost(d: dict) -> Fig:
    """AI cost per question at list prices: each model's measured tokens on the factory test × its price (W&B Inference
    for the open models, a trained LoRA billed as its base model; Anthropic's API for Claude Haiku 5.5)."""
    f = Fig(1000, 250)
    c, p = d["cost"], d["prices"]
    # (numbers() key, label, the model's color)
    keys = [("big", NBIG, BIG), ("v31", N31, V31), ("base", NBASE, BASE), ("haiku", NHAIKU, HAIKU)]
    # dollars to 5 decimals: a question costs a fraction of a cent
    hbars(f, 0, 0, 640, [n for _, n, _ in keys], [c[k]["usd"] for k, _, _ in keys], [col for _, _, col in keys],
          lambda v: f"${v:.5f}", title="AI cost per question, 3 samples, at list prices", label_w=190, row_h=54)
    # right of the bars: the list prices, then the measured tokens behind each cost
    f.text(680, 9, "Price per 1M tokens, input / output", size=13.5, weight="bold")
    f.text(680, 40, f"{NBIG}: ${p['big'][0]:.2f} / ${p['big'][1]:.2f}", size=13, color=INK2)
    f.text(680, 64, f"Qwen3.8-27B (and its LoRA): ${p['27b'][0]:.2f} / ${p['27b'][1]:.2f}", size=13, color=INK2)
    f.text(680, 88, f"{NHAIKU} (Anthropic): ${p['haiku'][0]:.2f} / ${p['haiku'][1]:.2f}", size=13, color=INK2)
    f.text(680, 128, "Tokens per question (3 samples)", size=13.5, weight="bold")
    for i, (k, n, _) in enumerate(keys):
        f.text(680, 159 + i * 24, f"{n}: {c[k]['in'] / 1e3:.1f}k in, {c[k]['out'] / 1e3:.1f}k out", size=13,
               color=INK2)
    return f


def fig_case(d: dict) -> Fig:
    """The case for the fine-tuned 27B against gpt-oss-120b and Claude Haiku 5.5, as small multiples (each panel on its own scale, never a
    shared axis): strict accuracy (exact columns) on the three new databases, seconds to answer and output tokens a factory question, and
    a month of the cheapest CoreWeave GPU each open model fits on (prices_gpu.json); Claude Haiku 5.5's weights aren't
    released, so its slot there says "API only"."""
    c = d["case"]
    f = Fig(1000, 250)
    series = [(N31, V31), (NBIG, BIG), (NHAIKU, HAIKU)]
    names = ((N31, "v31"), (NBIG, "big"), (NHAIKU, "haiku"))
    legend(f, 0, 10, series)  # one legend for the four panels
    panels = [("Strict accuracy", ["exact columns, 3 new databases"], {"": c["strict"]}, lambda v: f"{v:.1f}%", 100),
              ("Seconds to answer", ["median, factory test"], {"": c["latency"]}, lambda v: f"{v:.1f} s", None),
              ("Output tokens a question", ["3 samples, factory test"], {"": c["out_tokens"]},
               lambda v: f"{v / 1e3:.1f}k", None),
              # whole dollars, halves rounded up as the report's table does ($2.65 × 730 h = $1,934.50 is $1,935)
              ("GPU to run it, a month", ["one CoreWeave GPU"], {"": c["gpu_month"]}, lambda v: f"${int(v + 0.5):,}",
               None)]
    w, gap = 232, 24  # four 232-wide panels, 24 apart
    for i, (title, cats, vals, fmt, vmax) in enumerate(panels):
        # (category, model name) -> value; a one-category panel keeps its values under the key ""
        val = {(cat, name): vals[cat if cat in vals else ""][key] for cat in cats for name, key in names}
        vbars(f, i * (w + gap), 30, w, 220, cats, series, val, fmt, title=title, vmax=vmax, show_legend=False)
    # where Haiku's GPU bar would stand (vbars' geometry: one category, three bars centered in the panel)
    n, x = len(series), 3 * (w + gap)
    bw = min(58.0, (w * 0.74 - 2 * (n - 1)) / n)
    bx = x + w / 2 - (n * bw + 2 * (n - 1)) / 2 + 2 * (bw + 2)
    f.text(bx + bw / 2, 30 + 220 - 22 - 12, "API only", size=11, color=MUTED, align="center")
    return f


def fig_cards(d: dict) -> Fig:
    """Three cards for the cost analysis, a month at the assumed volume: the analyst cost of escalating 1% of the
    questions, the cost of 1% being wrong, and the AI cost of every question with gpt-oss-120b (Claude Haiku 5.5's
    under it)."""
    f = Fig(1000, 200)
    c = d["cards"]
    cards = [(f"¥{c['escalated_1pct']:,.0f}", "per 1% escalated, a month",
              f"{c['q_per_pct']:.0f} questions × {c['minutes']:.0f} min"),
             (f"¥{c['wrong_1pct']:,.0f}", "per 1% wrong, a month", f"{c['q_per_pct']:.0f} × ¥{c['wrong_yen']:,.0f}"),
             (f"${c['ai_usd']:.2f}", f"AI cost of {c['questions']:,} questions",
              f"gpt-oss-120b · {NHAIKU}: ${c['ai_usd_haiku']:.2f}")]
    for i, (big, cap, sub) in enumerate(cards):
        x = i * 340  # three 320-wide cards, 20 apart
        f.box(x, 0, x + 320, 190, NAVY)
        f.text(x + 160, 62, big, size=44, weight="bold", color=SKY, align="center")
        f.text(x + 160, 120, cap, size=19, weight="bold", color=WHITE, align="center")
        f.text(x + 160, 154, sub, size=16, color=PALE, align="center")
    return f


# The training data holds each fiscal-calendar and targeted example 5 times (build_mix.py --calendar-repeat 5,
# extend_mix.py --repeat 5), so a few hundred examples keep their weight among ~15,000
REPEAT = 5
# Where a data set's questions, SQL and Japanese come from: fig_data_sources' legend, in the categorical slots' order
ORIGINS = {"ours": ("Generated by our code (synthetic)", V31), "people": ("Public benchmark, Japanese by people", BIG),
           "mt": ("Public benchmark, our machine translation", BASE)}


def data_sources(results: Path = RESULTS) -> dict:
    """The training data by source and the public test sets by size, each with its origin (an ORIGINS key): what
    fig_data_sources draws and the report's appendix states. Read from files a fresh clone has after make results:
    results/mix_v3_stats.json (build_mix.py's counts), data/sft_measure_v31.jsonl (the targeted examples) and the test
    sets in data/."""
    mix = json.loads((results / "mix_v3_stats.json").read_text())
    calendar = mix["calendar/kept"] // REPEAT  # the distinct fiscal-calendar examples (sft-gold-v2's)
    assert calendar * REPEAT == mix["calendar/kept"], mix["calendar/kept"]
    targeted = len(read_jsonl(ROOT / "data" / "sft_measure_v31.jsonl"))
    # (label, examples, origin, how the count is made up), the largest first in each group
    train = [("BIRD train", mix["bird/kept"], "mt", ""), ("Spider train", mix["spider/kept"], "people", ""),
             ("Calendar examples (logistics)", calendar * REPEAT, "ours", f"{calendar} × {REPEAT}"),
             ("Targeted examples (logistics)", targeted * REPEAT, "ours", f"{targeted} × {REPEAT}")]
    sizes = {s: len(read_jsonl(ROOT / "data" / f"{s}.jsonl"))  # questions per test set
             for s in ("bird_dev_ja", "spider_dev_ja", "manufacturing_ja", "bird_dev_ja_flagged")}
    tests = [("BIRD test", sizes["bird_dev_ja"], "mt", ""), ("Spider test", sizes["spider_dev_ja"], "people", ""),
             ("Manufacturing (2 BIRD databases)", sizes["manufacturing_ja"], "mt", ""),
             ("BIRD test, flagged translations", sizes["bird_dev_ja_flagged"], "mt", "")]
    return {"train": train, "tests": tests, "calendar": calendar, "targeted": targeted, "sizes": sizes}


def fig_data_sources(d: dict) -> Fig:
    """The training data by source and the public test sets by size (data_sources()), each bar colored by where its
    questions and Japanese come from. One scale for both groups, so the test sets read at their size next to the
    training data."""
    f = Fig(1000, 352)
    s = d["data"]
    # one legend item per fixed slot: legend()'s estimated widths run short for labels this long, and the next swatch
    # would overlap the previous label
    for x, item in zip((0, 280, 580), ORIGINS.values()):
        legend(f, x, 10, [item])
    vmax = max(n for _, n, _, _ in s["train"]) * 1.18  # the shared scale: room for the label after the longest bar
    groups = ((30, f"Training data: {sum(r[1] for r in s['train']):,} examples (sft-mix-v3.1)", s["train"]),
              (196, f"Public test sets: {sum(r[1] for r in s['tests']):,} questions", s["tests"]))
    for top, title, rows in groups:
        hbars(f, 0, top, 1000, [r[0] for r in rows], [r[1] for r in rows], [ORIGINS[r[2]][1] for r in rows],
              lambda v: f"{v:,}", title=title, label_w=250, vmax=vmax,
              texts=[f"{n:,}" + (f" ({how})" if how else "") for _, n, _, how in rows])
    return f


def numbers(results: Path = RESULTS) -> dict:
    """Every number the charts show, from the logged results.

    The comments below name the chart each key feeds. A record is run_eval.py's result for one question: correct (its
    SQL returned the gold rows), confidence (the share of the 3 samples that agree), guard_verdict (the 年度
    guardrail's), category, cost_usd and tokens. Shares come out in % (0-100)."""
    # The project's imports live here, not at the top: ja_sql.business imports weave, which the preview environment
    # (vl-convert-python only, see preview()) doesn't have. src/ holds the ja_sql package.
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from ja_sql.business import guard_effect, load_assumptions, summarize
    from ja_sql.stats import mcnemar_exact

    a = load_assumptions(ROOT / "business_assumptions.json")  # volume, analyst time and pay, the 1% wrong limit
    from ja_sql.models import load_prices, price_for

    s31, big, base, big0, hk, hk0 = FT_RUNS, BIG_RUNS, BASE_RUNS, BIG0_RUNS, HAIKU_RUNS, HAIKU0_RUNS
    # each configuration's records per run (results/<name>_t0..t2.jsonl); gpt-oss and Claude Haiku 5.5 without the
    # glossary ran once; Claude Haiku 5.5's scored with the answer contained (results/lenient/: the same records, tokens
    # and timings, with correct re-scored)
    runs = {k: [read_jsonl(results / f"{k}_t{t}.jsonl") for t in range(3)] for k in (s31, big, base)}
    runs[big0] = [read_jsonl(results / f"{big0}_t0.jsonl")]
    runs[hk] = [read_jsonl(results / "lenient" / f"{hk}_t{t}.jsonl") for t in range(3)]
    runs[hk0] = [read_jsonl(results / "lenient" / f"{hk0}_t0.jsonl")]

    def acc(recs):  # execution accuracy, %
        return 100 * sum(r["correct"] for r in recs) / len(recs)

    def chosen(recs, guard="mismatch"):
        """The operating point summarize() picks: the confidence threshold with the most safe automation whose wrong
        rate stays within the limit (1%). guard "mismatch" means the guardrail is on; "off", confidence only."""
        return summarize(recs, a, guard=guard)["chosen"]

    def mean(xs):
        return sum(xs) / len(xs)

    # fig_benchmark: per configuration, the mean over its runs of the three shares of all questions
    d = {"benchmark": []}
    for name, k in (("gpt-oss-120b + glossary", big), ("gpt-oss-120b, no glossary", big0),
                    ("fine-tuned 27B + glossary", s31), ("27B, not fine-tuned, + glossary", base),
                    (f"{NHAIKU} + glossary", hk), (f"{NHAIKU}, no glossary", hk0)):
        cs = [chosen(r) for r in runs[k]]
        d["benchmark"].append((name, {"auto": mean([100 * c["automation_rate"] for c in cs]),
                                      "wrong": mean([100 * c["wrong_rate"] for c in cs]),
                                      "esc": mean([100 * c["escalation_rate"] for c in cs]),
                                      "note": "scored with the answer contained: it adds columns"
                                      if k in (hk, hk0) else ""}))
    # fig_factory_runs and fig_safe_runs: accuracy and safe automation per run
    d["acc_runs"] = {"v31": [acc(r) for r in runs[s31]], "big": [acc(r) for r in runs[big]],
                     "haiku": [acc(r) for r in runs[hk]]}
    d["safe_runs"] = {k: [100 * chosen(r)["automation_rate"] for r in runs[m]]
                      for k, m in (("v31", s31), ("big", big), ("haiku", hk))}
    # fig_unseen: lenient accuracy (results/lenient/, rescore_lenient.py) on each unseen database, one run (t0)
    d["unseen"] = {split: {key: acc(read_jsonl(results / "lenient" / f"{m}-{split}_t0.jsonl"))
                           for key, m in (("base", base), ("v31", s31), ("big", big), ("haiku", hk))}
                   for split in ("manufacturing_ja", "spider_dev_ja", "bird_dev_ja")}
    # fig_compare: the measures of Weave's evaluation comparison page, run 1 of each model on the factory test and
    # Spider dev: execution accuracy with exact columns (Weave's score) and with the answer contained (results/lenient/),
    # the share of answers grounded (re-scored with the date fix: results/grounded/, rescore_grounded.py), tokens a
    # question (input and output, 3 samples) and seconds
    d["compare"] = {}
    for test, suffix in (("factory", ""), ("spider", "-spider_dev_ja")):
        for key, m in (("v31", s31), ("big", big), ("haiku", hk)):
            recs = read_jsonl(results / f"{m}{suffix}_t0.jsonl")
            regrounded = read_jsonl(results / "grounded" / f"{m}{suffix}_t0.jsonl")
            d["compare"].setdefault(test, {})[key] = {
                "acc": acc(recs), "acc_contained": acc(read_jsonl(results / "lenient" / f"{m}{suffix}_t0.jsonl")),
                "grounded": 100 * mean([r["grounded"] for r in regrounded]),
                "tokens": mean([r["input_tokens"] + r["output_tokens"] for r in recs]),
                "seconds": mean([r["latency_s"] for r in recs])}
    # fig_glossary: each model's first run without (g0) and with (g1) the glossary; accuracy per question category
    def glossary_effect(g0: list[dict], g1: list[dict]) -> dict:
        by = {}
        for label, recs in (("no glossary", g0), ("with the glossary", g1)):
            cat: dict[str, list] = {}
            for r in recs:
                cat.setdefault(r["category"], []).append(r["correct"])
            by[label] = {k: 100 * sum(v) / len(v) for k, v in cat.items()}
        # p: McNemar's exact test pairs the two runs question by question (same ids, same order) and counts only the
        # questions exactly one of them got right
        ids = sorted(r["id"] for r in g0)
        c0, c1 = {r["id"]: r["correct"] for r in g0}, {r["id"]: r["correct"] for r in g1}
        return {"by_category": by, "acc": (acc(g0), acc(g1)),
                "safe": (100 * chosen(g0)["automation_rate"], 100 * chosen(g1)["automation_rate"]),
                "p": mcnemar_exact([c0[i] for i in ids], [c1[i] for i in ids])["p_value"]}

    d["glossary"] = {"big": glossary_effect(runs[big0][0], runs[big][0]),
                     "haiku": glossary_effect(runs[hk0][0], runs[hk][0])}
    # fig_guard_effect: per configuration, mean safe automation with the guardrail off and on. Summed over the runs
    # that meet the 1% limit: what the guardrail did to the answers confidence alone would send out at that run's
    # threshold (records keep the guardrail's verdict even with it off, so both are scored from the same run)
    effect = {"prevented": 0, "false_alarms": 0, "missed": 0}
    auto = {}
    for key, k in (("big0", big0), ("big", big), ("v31", s31), ("haiku0", hk0), ("haiku", hk)):
        off = mean([100 * chosen(r, "off")["automation_rate"] for r in runs[k]])
        on = mean([100 * chosen(r)["automation_rate"] for r in runs[k]])
        auto[key] = (off, on)
        for r in runs[k]:
            c = chosen(r)
            if c["meets_target"]:  # a run that can't meet it escalates everything (no threshold): nothing to block
                e = guard_effect(r, threshold=c["threshold"], guard="mismatch")
                for x in effect:
                    effect[x] += e[x]
    d["guard"] = {"auto": auto, "effect": effect}
    # AI cost per question at W&B Inference list prices: each record's cost_usd is its tokens (3 samples) × the price
    # (run_eval.py; a trained LoRA is priced as its base model)
    d["cost"] = {key: {"usd": mean([x["cost_usd"] for r in runs[k] for x in r]),
                       "in": mean([x["input_tokens"] for r in runs[k] for x in r]),
                       "out": mean([x["output_tokens"] for r in runs[k] for x in r])}
                 for key, k in (("big", big), ("v31", s31), ("base", base), ("haiku", hk))}
    prices = load_prices()  # USD per 1M tokens, [input, output], by model ID (prices.json)
    d["prices"] = {"big": price_for("openai/gpt-oss-120b", prices), "27b": price_for("Qwen/Qwen3.8-27B", prices),
                   "haiku": price_for("claude-haiku-5-5", prices)}  # Anthropic's API list price
    # fig_case: the fine-tuned 27B against gpt-oss-120b and Claude Haiku 5.5. Exact-format (strict) accuracy, averaged
    # over the three new databases; median seconds and mean output tokens a factory question; and a month (730 h) of the
    # cheapest CoreWeave GPU each open model fits on, at its single-GPU inference price (prices_gpu.json); Haiku: None
    gpu = json.loads((ROOT / "prices_gpu.json").read_text())
    d["case"] = {"strict": {key: mean([acc(read_jsonl(results / f"{k}-{s}_t0.jsonl"))
                                       for s in ("manufacturing_ja", "spider_dev_ja", "bird_dev_ja")])
                            for key, k in (("v31", s31), ("big", big), ("haiku", hk))},
                 "latency": {key: statistics.median(x["latency_s"] for r in runs[k] for x in r)
                             for key, k in (("v31", s31), ("big", big), ("haiku", hk))},
                 "out_tokens": {key: d["cost"][key]["out"] for key in ("v31", "big", "haiku")},
                 "usd_wandb": {key: d["cost"][key]["usd"] for key in ("v31", "big")},
                 "gpu_month": {key: gpu["coreweave"][gpu["runs_on"][key]["coreweave"]] * gpu["hours_per_month"]
                               for key in ("v31", "big")} | {"haiku": None}}
    # fig_cards, in yen from the business assumptions: 1% of a month's questions is q / 100 questions
    q, minutes, wrong_yen = a["questions_per_month"], a["analyst_minutes_per_question"], a["cost_per_wrong_answer_yen"]
    per_pct = q / 100
    d["cards"] = {"questions": q, "minutes": minutes, "q_per_pct": per_pct, "wrong_yen": wrong_yen,
                  "escalated_1pct": per_pct * minutes / 60 * a["analyst_yen_per_hour"],
                  "wrong_1pct": per_pct * wrong_yen, "ai_usd": d["cost"]["big"]["usd"] * q,
                  "ai_usd_haiku": d["cost"]["haiku"]["usd"] * q}
    # fig_data_sources: the training data by source and the public test sets by size, with their origins
    d["data"] = data_sources(results)
    tr = results / "training_run.json"  # build_deck_report.py writes it from training_run() when publishing
    d["training_run"] = json.loads(tr.read_text()) if tr.exists() else None
    return d


def training_run(api, entity: str, project: str) -> dict:
    """The fine-tuned model's training run (TRAINING_RUN, CoreWeave Serverless SFT) from its per-step history: steps,
    time from submission to the first step and from the first step to the last, the loss at the start and at the end,
    tokens, median tokens/s and peak memory, the learning rate's path (first step, peak and its step, last step); the
    GPU's median utilization and power from the run's system metrics; the pauses between steps (pauses); the LoRA's
    rank and alpha from its Artifact; the training settings from the run's config; and the mean of each metric the
    report charts (mean), tensor-core activity among them.

    api is a wandb.Api (the public, read-only API). build_deck_report.py saves the result as results/training_run.json,
    which its check() and fig_training_run read."""
    from datetime import datetime

    r = api.run(f"{entity}/{project}/{TRAINING_RUN}")  # by path: entity/project/run ID
    # per step: its number, the loss, the learning rate, throughput, the tokens in the step (without padding, and
    # those the loss is computed on), peak memory, and the row's wall-clock time (Unix seconds)
    keys = ["sft/gradient_step", "sft/loss/train", "sft/loss/learning_rate", "sft/throughput/train_logical_tok_per_s",
            "sft/data/gradient_step_nonpadding_logical_tokens", "sft/data/gradient_step_loss_bearing_tokens",
            "sft/pipeline/peak_memory_bytes", "_timestamp"]
    # one row per step; the last row holds the run's averages (train/*) and no step, so it is left out.
    # scan_history pages through every row (history() would sample 500); sorted by step, so first and last are the
    # start and the end
    steps = sorted((h for h in r.scan_history(keys=keys) if h.get("sft/gradient_step") is not None),
                   key=lambda h: h["sft/gradient_step"])
    loss = [h["sft/loss/train"] for h in steps]
    peak = max(steps, key=lambda h: h["sft/loss/learning_rate"])  # the step with the highest learning rate
    tps = sorted(h["sft/throughput/train_logical_tok_per_s"] for h in steps)  # sorted, for the median
    # GPU metrics are keyed by the worker that logged them; the training worker's series is the longest (a second
    # worker only uploaded the LoRA at the end)
    # The system stream holds the machine metrics; samples=100_000 is enough to read them all (the default is 500).
    # A key looks like system.gpu.0.gpu/l:<worker>: [./] takes either separator, \b ends the metric's name.
    series: dict[str, list[float]] = {}
    for row in r.history(stream="system", pandas=False, samples=100_000):
        for k, v in row.items():
            if v is not None and re.match(r"system[./]gpu\.0\.(gpu|powerWatts|pipeTensorActive)\b", k):
                series.setdefault(k, []).append(v)

    def gpu_median(metric: str) -> float | None:
        """The median of the longest series of this GPU 0 metric (the training worker's); None if the run has none."""
        found = [v for k, v in series.items() if re.match(rf"system[./]gpu\.0\.{metric}\b", k)]
        return sorted(max(found, key=len))[len(max(found, key=len)) // 2] if found else None

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    # The gradient norm, per step, in a scan of its own: scan_history keeps only rows with every key asked for, so
    # adding it to keys above could change which steps the other numbers count
    grad = [h["sft/loss/grad_norm"] for h in r.scan_history(keys=["sft/gradient_step", "sft/loss/grad_norm"])
            if h.get("sft/gradient_step") is not None and h.get("sft/loss/grad_norm") is not None]
    util = max((v for k, v in series.items() if re.match(r"system[./]gpu\.0\.gpu\b", k)), key=len, default=[])
    # the share of time the GPU's tensor cores were busy (DCGM's tensor pipe; the training worker's series)
    tensor = max((v for k, v in series.items() if re.match(r"system[./]gpu\.0\.pipeTensorActive\b", k)), key=len,
                 default=[])
    # the pauses: [step, seconds] for each step logged more than 10 s after the one before (a step takes about 1.4 s),
    # where the job stopped, as it does to save a checkpoint
    pauses = [[b["sft/gradient_step"], round(b["_timestamp"] - a["_timestamp"], 1)] for a, b in zip(steps, steps[1:])
              if b["_timestamp"] - a["_timestamp"] > 10]

    # the LoRA's PEFT config (rank r, lora_alpha): one file of the Artifact, downloaded without the weights
    entry = api.artifact(f"{entity}/{project}/{TRAINING_LORA}", type="lora").get_entry("adapter_config.json")
    lora = json.loads(Path(entry.download(root=str(ROOT / "artifacts" / TRAINING_LORA))).read_text())
    # created_at: the run's creation, at submission (ISO 8601, UTC). A trailing Z becomes +00:00, which fromisoformat
    # also accepts before Python 3.11; .timestamp() gives Unix seconds, like the steps' _timestamp.
    submitted = datetime.fromisoformat(r.created_at.replace("Z", "+00:00")).timestamp()
    # loss: the mean of the first 10 and of the last 100 steps, since one step's loss is noisy; tokens/s: the median
    return {"id": r.id, "name": r.name, "base_model": r.config["base_model"], "steps": len(steps),
            "last_step": steps[-1]["sft/gradient_step"], "lora_r": lora["r"], "lora_alpha": lora["lora_alpha"],
            "to_first_step_s": steps[0]["_timestamp"] - submitted,
            "wall_s": steps[-1]["_timestamp"] - steps[0]["_timestamp"],
            "loss_start": sum(loss[:10]) / 10, "loss_end": sum(loss[-100:]) / 100, "tokens_s": tps[len(tps) // 2],
            "tokens": sum(h["sft/data/gradient_step_nonpadding_logical_tokens"] for h in steps),
            "loss_tokens": sum(h["sft/data/gradient_step_loss_bearing_tokens"] for h in steps),
            "peak_mem_gib": max(h["sft/pipeline/peak_memory_bytes"] for h in steps) / 2**30,
            "lr": {"first": steps[0]["sft/loss/learning_rate"], "peak": peak["sft/loss/learning_rate"],
                   "peak_step": peak["sft/gradient_step"], "last": steps[-1]["sft/loss/learning_rate"]},
            "gpu_util": gpu_median("gpu"), "gpu_power_w": gpu_median("powerWatts"), "pauses": pauses,
            # the mean of each charted metric: over every step for the five per-step charts, over the training
            # worker's system samples for GPU utilization and tensor-core activity; grad_steps counts the steps with a
            # norm
            "mean": {"loss": mean(loss), "lr": mean([h["sft/loss/learning_rate"] for h in steps]),
                     "grad_norm": mean(grad), "grad_steps": len(grad),
                     "tokens_s": mean([h["sft/throughput/train_logical_tok_per_s"] for h in steps]),
                     "peak_mem_bytes": mean([h["sft/pipeline/peak_memory_bytes"] for h in steps]),
                     "gpu_util": mean(util), "gpu_samples": len(util), "tensor_active": mean(tensor)},
            # the settings train_sft_serverless.py submitted (the run's config): peak learning rate, examples a step,
            # passes over the data, learning-rate schedule, the share of steps that warm the learning rate up
            "config": {k: r.config.get(k) for k in ("peak_lr", "batch_size", "epochs", "schedule", "warmup_ratio")}}


def training_example(path: Path | None = None) -> dict | None:
    """The training row the report shows, as the model saw it: the first fiscal-calendar row about 年度 (what those
    examples teach) whose final query is short enough to read (at most 150 characters). Its database, question, tool
    definitions and messages; None without the local copy of the Artifact (artifacts/sft-mix-v3.1:v0, downloaded when
    publishing)."""
    path = path or ROOT / "artifacts" / f"{TRAINING_DATA}:v0" / "sft_mix_v31.jsonl"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        for line in fh:  # in file order, so the same row is picked every time
            row = json.loads(line)
            if row["source"] != "calendar":
                continue
            msgs = row["messages"]
            # every tool call the assistant made; its run_sql queries, the last one being the final query
            calls = [tc["function"] for m in msgs if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
            sql = [json.loads(c["arguments"])["sql"] for c in calls if c["name"] == "run_sql"]
            question = next(m["content"] for m in msgs if m["role"] == "user")  # the first user message
            if sql and len(sql[-1]) <= 150 and "年度" in question:
                return {"db": row["db_id"], "question": question, "tools": row["tools"], "messages": msgs}
    return None


# The factory database's tables (fig_schema, in the appendix): what each table and column holds, in English (the
# Japanese report's through L()). Everything else the diagram reads from data/factory.db itself (schema()): the tables,
# their columns, types and keys, what each key points to and the row counts, so it can't drift from the data.
# fig_schema() fails on a table or column described here that the database lacks, or the other way round.
SCHEMA_GLOSS = {"工場": "plants", "製品": "products", "生産実績": "daily production", "設備": "machines",
                "停止記録": "machine stops"}
SCHEMA_MEANING = {
    "工場": {"工場ID": "plant number", "工場名": "plant name", "所在地": "prefecture"},
    "製品": {"製品ID": "product number", "製品名": "product name", "製品区分": "product category"},
    "生産実績": {"実績ID": "record number", "工場ID": "the plant", "製品ID": "the product",
                 "生産日": "the day, 'YYYY-MM-DD'", "生産数": "units made", "不良数": "units defective"},
    "設備": {"設備ID": "machine number", "工場ID": "the plant it's in", "設備名": "machine type"},
    "停止記録": {"記録ID": "record number", "設備ID": "the machine", "停止日": "the day, 'YYYY-MM-DD'",
                 "停止分": "minutes stopped", "原因": "the cause"}}


def schema(db: Path = ROOT / "data" / "factory.db") -> dict:
    """A database's tables in the order they were created: {table: {"columns": [(name, type, is the primary key)],
    "refs": {foreign key column: the table it points to}, "rows": row count}}, read-only."""
    import sqlite3
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        out = {}
        for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid").fetchall():
            q = '"' + t.replace('"', '""') + '"'
            out[t] = {"columns": [(c[1], c[2], c[5] > 0) for c in con.execute(f"PRAGMA table_info({q})")],
                      "refs": {r[3]: r[2] for r in con.execute(f"PRAGMA foreign_key_list({q})")},
                      "rows": con.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0]}
        return out
    finally:
        con.close()


def fig_schema() -> Fig:
    """The factory database's five tables (schema()): a box each with its columns, their types, the primary key (PK)
    and each foreign key (FK → the table it points to); an arrow from each foreign key's table to the table it points
    to, labeled with the column they join on. The records (生産実績, 停止記録) sit below the names they point to."""
    s = schema()
    assert set(s) == set(SCHEMA_GLOSS) == set(SCHEMA_MEANING), "describe the tables of data/factory.db, and only those"
    for t, info in s.items():
        assert [c for c, _, _ in info["columns"]] == list(SCHEMA_MEANING[t]), (t, "describe its columns, in order")
    f = Fig(1000, 510)
    W, HEAD, ROW = 470, 36, 24  # a box's width, its header's height and a column's
    at = {"製品": (0, 0), "工場": (530, 0), "生産実績": (0, 170), "設備": (530, 170), "停止記録": (530, 340)}
    for t, (x, y) in at.items():
        cols, refs = s[t]["columns"], s[t]["refs"]
        f.box(x, y, x + W, y + HEAD + ROW * len(cols) + 8, WHITE, EDGE, 1.2)
        f.text(x + 14, y + 19, t, size=14, weight="bold", color=ON, raw=True)  # database names: as they are
        f.text(x + 30 + tw(t, 14), y + 19, SCHEMA_GLOSS[t], size=12.5, color=INK2)
        f.text(x + W - 14, y + 19, f"{s[t]['rows']:,} rows", size=12, color=MUTED, align="right")
        f.line(x, y + HEAD, x + W, y + HEAD, EDGE, 1.0)
        for i, (c, kind, pk) in enumerate(cols):
            cy = y + HEAD + 4 + ROW * i + ROW / 2
            f.text(x + 14, cy, c, size=12.5, raw=True)
            f.text(x + 100, cy, kind, size=11.5, color=MUTED, raw=True)
            if pk or c in refs:
                f.text(x + 170, cy, "PK" if pk else f"FK → {refs[c]}", size=11.5, weight="bold", color=ON, raw=True)
            f.text(x + 250, cy, SCHEMA_MEANING[t][c], size=12, color=INK2)
    # each foreign key: the arrow from its table's edge to the edge of the table it points to, and its column's name
    arrows = {("生産実績", "製品ID"): ([(150, 170), (150, 117)], (160, 143, "left")),
              ("生産実績", "工場ID"): ([(400, 170), (400, 143), (640, 143), (640, 117)], (520, 131, "center")),
              ("設備", "工場ID"): ([(870, 170), (870, 117)], (880, 143, "left")),
              ("停止記録", "設備ID"): ([(760, 340), (760, 287)], (770, 313, "left"))}
    assert set(arrows) == {(t, c) for t in s for c in s[t]["refs"]}, "an arrow for every foreign key"
    for (t, c), (pts, (lx, ly, align)) in arrows.items():
        f.arrow(pts, HILITE, 1.6)
        f.text(lx, ly, c, size=11.5, color=INK2, align=align, raw=True)
    # how to read it, in the corner the tables leave free
    f.box(0, 384, W, 506, PANEL, EDGE, 1.0)
    f.text(14, 405, "Reading the diagram", size=13.5, weight="bold", color=ON)
    f.text(14, 430, "PK: the table's key, one number per row\nFK → 製品: a key of the table named; the arrow is the "
           "join\nAn arrow runs from many rows to one: every production\nrecord names one plant and one product",
           size=12, color=INK2, lh=19)
    return f


# ---------- registry, spec, preview ----------

# figure key -> (builder, takes the numbers?). A new figure goes here and in SIZES, and chart("<key>") puts it in
# build_deck_report.blocks().
# A key also names the figure's table in the figures run's summary, which its report panel reads (summaryTable).
FIGURES = {"fig_training": (fig_training, False),
           "fig_agreement": (fig_agreement, False), "fig_guardrail": (fig_guardrail, False),
           "fig_training_run": (lambda d: fig_training_run(d["training_run"]), True),
           "fig_benchmark": (fig_benchmark, True), "fig_factory_runs": (fig_factory_runs, True),
           "fig_unseen": (fig_unseen, True), "fig_compare": (fig_compare, True), "fig_safe_runs": (fig_safe_runs, True),
           "fig_glossary": (fig_glossary, True), "fig_guard_effect": (fig_guard_effect, True),
           "fig_cost": (fig_cost, True), "fig_case": (fig_case, True), "fig_cards": (fig_cards, True),
           "fig_data_sources": (fig_data_sources, True), "fig_schema": (fig_schema, False)}
# the figures' sizes, so the report can size its panels without the data
# (draw_all() checks every figure against its entry)
SIZES = {"fig_training": (1000, 590), "fig_agreement": (1000, 150),
         "fig_guardrail": (1000, 372),
         "fig_training_run": (1000, 180), "fig_benchmark": (1000, 376), "fig_factory_runs": (1000, 300),
         "fig_unseen": (1000, 320), "fig_compare": (1000, 480), "fig_safe_runs": (1000, 290),
         "fig_glossary": (1000, 520),
         "fig_guard_effect": (1000, 300), "fig_cost": (1000, 250), "fig_case": (1000, 250), "fig_cards": (1000, 200),
         "fig_data_sources": (1000, 352), "fig_schema": (1000, 510)}


def label_overflows(fig: Fig, width) -> list[str]:
    """The labels that leave the box they start in (or the figure, when in no box), given width(text, size, weight)
    in design units. One label past the figure's edge makes the renderer shrink the whole figure to fit it, and then
    text overflows everywhere."""
    # boxes and segments wider than 40 units can hold a label; narrower ones are swatches and thin bar segments
    boxes = [r for r in fig.rows if r["kind"] in ("box", "seg") and r["x2"] - r["x"] > 40]
    out = []
    for r in fig.rows:
        if r["kind"] != "text" or not r["text"].strip():
            continue
        w = width(r["text"], r["size"], r["weight"])
        x0 = {"left": r["x"], "center": r["x"] - w / 2, "right": r["x"] - w}[r["align"]]  # the label's left edge
        # the boxes around the label's anchor point; the smallest of them is the one it sits in
        holders = [b for b in boxes
                   if b["x"] <= r["x"] <= b["x2"] and min(b["y"], b["y2"]) <= r["y"] <= max(b["y"], b["y2"])]
        box = min(holders, key=lambda b: (b["x2"] - b["x"]) * abs(b["y2"] - b["y"]), default=None)
        lo, hi = (box["x"] + 4, box["x2"] - 4) if box else (0, fig.w)  # 4 units of padding inside a box
        if x0 < lo - 0.5 or x0 + w > hi + 0.5:  # half a unit of slack for rounding
            out.append(r["text"])
    return out


def draw_all(d: dict) -> dict[str, Fig]:
    """Every registered figure, charts drawn from d = numbers(); each must match its size in SIZES, which the report
    sizes its panels by."""
    out = {}
    for key, (build, needs) in FIGURES.items():
        fig = build(d) if needs else build()
        assert (fig.w, fig.h) == SIZES[key], (key, fig.w, fig.h)
        out[key] = fig
    return out


def spec(values: list[dict] | None = None, width=None, height=None, font: str = FONT) -> dict:
    """The Vega-Lite spec that draws a figure's shapes. With values, a standalone spec for a local preview.

    Without values it is the custom-chart preset: W&B supplies the panel's table as the data source named "wandb" and
    replaces each ${field:NAME} with the table column the panel maps to it (chart_fields in build_deck_report.blocks()
    maps each to the column of the same name). The spec has one layer per kind of shape, each filtering the table to
    its own rows, and every encoding draws the row's own value (identity scales), so a figure looks exactly as its
    rows say."""
    def fld(n):  # a column: its name in a preview, a ${field:...} placeholder in the preset
        return n if values is not None else "${field:%s}" % n

    def raw(n, t="nominal"):  # the data value itself, through an identity scale; no legend
        if n in ("fill", "stroke"):
            # each color maps to itself; Vega-Lite's usual way, "scale": null, isn't honored by the report (PALETTE)
            scale = {"type": "ordinal", "domain": PALETTE, "range": PALETTE}
        elif n == "shape":
            scale = {"type": "ordinal", "domain": SHAPES, "range": SHAPES}
        else:  # sizes and widths, in px: a linear identity over 0-1000, without rounding
            scale = {"type": "linear", "domain": [0, 1000], "range": [0, 1000], "zero": True, "nice": False}
        return {"field": fld(n), "type": t, "scale": scale, "legend": {"disable": True}}

    # the figures draw their own labels: every part of the axes is hidden
    noaxis = {"labels": False, "ticks": False, "domain": False, "grid": False, "title": ""}

    # x to the right and y down, in design units. No "nice" rounding and no forced zero, so each scale's domain is the
    # data's extent, which the frame points fix at [0, w] and [0, h]; y is reversed, so a larger y is lower.
    pos = {"x": {"field": fld("x"), "type": "quantitative", "scale": {"nice": False, "zero": False}, "axis": noaxis},
           "y": {"field": fld("y"), "type": "quantitative", "scale": {"nice": False, "zero": False, "reverse": True},
                 "axis": noaxis}}
    span = {"x2": {"field": fld("x2")}, "y2": {"field": fld("y2")}}  # a rectangle's far corner, a rule's end
    tip = {"tooltip": {"field": fld("tip"), "type": "nominal"}}  # the hover tooltip

    def layer(test, mark, enc):  # one mark type, drawing the rows that pass test (a Vega expression)
        return {"transform": [{"filter": test}], "mark": mark, "encoding": {**pos, **enc}}

    def kind(k):  # the Vega expression "this row's kind is k"
        return f"datum['{fld('kind')}'] === '{k}'"

    # One layer per kind of shape. Later layers draw on top: frame, boxes, bars, segments, lines, dashes, arrowheads,
    # dots, and the text layers last.
    layers = [layer(kind("frame"), {"type": "point", "opacity": 0}, {}),  # invisible: they only fix the scales
              layer(kind("box"), {"type": "rect", "cornerRadius": 8},
                    {**span, "fill": raw("fill"), "stroke": raw("stroke"), "strokeWidth": raw("sw", "quantitative")}),
              layer(kind("bar"), {"type": "rect", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4},
                    {**span, "fill": raw("fill"), **tip}),
              layer(kind("seg"), {"type": "rect"}, {**span, "fill": raw("fill"), **tip}),
              layer(kind("line"), {"type": "rule"}, {**span, "color": raw("stroke"), "strokeWidth": raw("sw", "quantitative")}),
              layer(kind("dash"), {"type": "rule", "strokeDash": [5, 4]},  # 5 px dashes, 4 px gaps
                    {**span, "color": raw("stroke"), "strokeWidth": raw("sw", "quantitative")}),
              layer(kind("head"), {"type": "point", "filled": True, "opacity": 1},  # size: area in square px
                    {"shape": raw("shape"), "size": raw("size", "quantitative"), "color": raw("fill")}),
              layer(kind("dot"), {"type": "point", "filled": True, "opacity": 1, "shape": "circle", "stroke": WHITE,
                                  "strokeWidth": 1.5},
                    {"size": raw("size", "quantitative"), "color": raw("fill"), **tip})]
    # font size: the design size × TEXT_SCALE through a plain scale; no expression over the view's size (see TEXT_SCALE)
    text_size = {"field": fld("size"), "type": "quantitative", "legend": {"disable": True},
                 "scale": {"type": "linear", "domain": [0, 1000], "range": [0, 1000 * TEXT_SCALE], "zero": True,
                           "nice": False}}
    # Vega-Lite has no encoding channel for text alignment or font weight, so each (align, weight) pair gets a layer
    # with them as mark properties: 6 text layers. baseline "middle" centers each line vertically on its y.
    for align in ("left", "center", "right"):
        for weight in ("normal", "bold"):
            test = f"{kind('text')} && datum['{fld('align')}'] === '{align}' && datum['{fld('weight')}'] === '{weight}'"
            layers.append(layer(test, {"type": "text", "align": align, "baseline": "middle", "fontWeight": weight},
                                {"text": {"field": fld("text"), "type": "nominal"}, "size": text_size,
                                 "color": raw("fill")}))
    return {"$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            # the preset reads the panel's table, which W&B provides as the data source "wandb"
            "data": {"name": "wandb"} if values is None else {"values": values},
            # "container" fills the report panel; a preview passes sizes in px. x and y scale separately, so the
            # panel's height sets the vertical scale (build_deck_report.blocks() sizes each panel from SIZES)
            "width": width or "container", "height": height or "container",
            # fit the whole chart, its 6 px padding included, into that size
            "autosize": {"type": "fit", "contains": "padding"}, "padding": 6,
            # no border around the view, no axes, no legends; one font for every label
            "config": {"view": {"stroke": "transparent"}, "font": font, "axis": {"disable": True},
                       "legend": {"disable": True}}, "layer": layers}


def dump(figs: dict[str, Fig], path: Path) -> None:
    """Write every figure's size and rows to one JSON file, the input of preview() (--render)."""
    path.write_text(json.dumps({k: {"w": f.w, "h": f.h, "rows": f.rows} for k, f in figs.items()}, ensure_ascii=False))


def preview(path: Path, out: Path, scale: float = 1.6) -> list[Path]:
    """Render dumped figures with the report's spec, to look at them before publishing. Needs vl-convert-python,
    which the project's environment doesn't include: `uv venv vlc && uv pip install --python vlc/bin/python
    vl-convert-python==1.8.0`, then `vlc/bin/python scripts/report_figures.py --render FIGS.json --out DIR`."""
    import vl_convert as vlc
    # the system's font folders (macOS, then Linux), so labels render in real fonts, Japanese included
    for d in ("/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts", "/usr/share/fonts"):
        if Path(d).exists():
            vlc.register_font_directory(d)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, fig in json.loads(path.read_text()).items():
        p = out / f"{key}.png"
        # As the report draws it: 900 px wide (TEXT_SCALE), the panel's height. Arial: the browser falls through FONT
        # to a sans font; Arial is a little wider than the report's, so text that fits here fits there
        # scale: the PNG's pixels per px, for a sharp image
        p.write_bytes(vlc.vegalite_to_png(spec(fig["rows"], fig["w"] * TEXT_SCALE, fig["h"], font="Arial"),
                                          scale=scale))
        paths.append(p)
    return paths


if __name__ == "__main__":
    # Two steps in two environments: --dump needs the project's packages and results/, --render only vl-convert-python
    import argparse
    ap = argparse.ArgumentParser(description="Dump the report's figures (project environment) or render a dump "
                                             "(an environment with vl-convert-python).")
    ap.add_argument("--dump", type=Path, help="write every figure's shapes to this JSON file")
    ap.add_argument("--render", type=Path, help="render this JSON dump to PNGs")
    ap.add_argument("--out", type=Path, default=Path("figures-preview"))
    a = ap.parse_args()
    if a.dump:
        dump(draw_all(numbers()), a.dump)
        print("wrote", a.dump)
    if a.render:
        print("\n".join(str(p) for p in preview(a.render, a.out)))
