"""The W&B Report's figures, drawn by W&B itself rather than pasted in as screenshots.

A figure is a list of shapes in its own coordinates (x to the right, y down; 1 unit is about 1 px in a ~1,000 px
wide report panel): boxes, bars, lines, arrowheads, dots and text, one text row per line. Each figure is logged to
W&B as a wandb.Table and drawn by one Vega-Lite spec (spec(), saved in W&B as a custom-chart preset), so the same
shapes render identically in the report and in a local preview (preview(), vl-convert).

Charts are computed from the logged results (numbers()), diagrams are written out below. Colors follow the reference
data-viz palette, validated: the fine-tuned 27B, gpt-oss-120b and the untrained 27B keep one color each in every chart
(categorical slots 1-3); "setting off / on" comparisons of one model use a light/dark step of one hue (ordinal).
"""
import json
import re
from pathlib import Path

from _common import RESULTS, ROOT, read_jsonl

COLUMNS = ["kind", "x", "y", "x2", "y2", "fill", "stroke", "sw", "text", "size", "align", "weight", "shape", "tip"]
FONT = "Source Sans Pro, Source Sans 3, Helvetica Neue, Helvetica, Arial, Hiragino Sans, sans-serif"
# The report's fixed-width panels draw a figure's 1,000 design units 900 px wide (measured), so text is drawn at 0.9
# of its design size, through a plain scale. A size computed from the view's width and height comes out empty in the
# report's renderer: the canvas then falls back to its default font, 10 px and never bold, whatever the design says.
TEXT_SCALE = 0.9
INK, INK2, MUTED, RULE, GRID, WHITE = "#0b0b0b", "#52514e", "#8a8985", "#c9c8c3", "#e9e8e4", "#ffffff"
V31, BIG, BASE = "#2a78d6", "#eb6834", "#1baf7a"  # fine-tuned 27B (trained on v3.1), gpt-oss-120b, 27B not fine-tuned
OFF, ON = "#86b6ef", "#1c5cab"  # one model with a setting off / on (ordinal pair)
WRONG, ESCALATED = "#e34948", "#d6d5d0"
PANEL, EDGE, HILITE, NAVY, PALE = "#f1f5fc", "#b7d3f6", "#2a78d6", "#1d2733", "#cde2fb"
SKY, ODD = "#7fd3f7", "#fdecec"  # numbers on dark tiles; a sample that disagrees
# Every color a figure may use. The spec maps colors through this list one to one (no "scale": null, which the
# report renderer doesn't honor), so a color outside it would be remapped: tests check that none is.
PALETTE = sorted({INK, INK2, MUTED, RULE, GRID, WHITE, V31, BIG, BASE, OFF, ON, WRONG, ESCALATED, PANEL, EDGE, HILITE,
                  NAVY, PALE, SKY, ODD, "transparent"})
SHAPES = ["circle", "triangle-down", "triangle-left", "triangle-right", "triangle-up"]
N31, NBIG, NBASE = "fine-tuned 27B", "gpt-oss-120b", "27B, not fine-tuned"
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


def tw(s: str, size: float) -> float:
    """Approximate rendered width of one line of text (Japanese characters are a full em)."""
    w = 0.0
    for ch in s:
        if ord(ch) > 0x2E80:
            w += 1.0
        elif ch == " ":
            w += 0.27
        elif ch.isupper() or ch in "mwMW%@":
            w += 0.64
        elif ch in "il.,:;'|!()[]":
            w += 0.27
        else:
            w += 0.53
    return w * size


class Fig:
    def __init__(self, w: float, h: float):
        self.w, self.h = w, h
        self.rows: list[dict] = []
        self._add("frame", 0, 0)
        self._add("frame", w, h)

    def _add(self, kind, x, y, x2=None, y2=None, fill="transparent", stroke="transparent", sw=0.0, text="",
             size=0.0, align="left", weight="normal", shape="", tip=""):
        self.rows.append({"kind": kind, "x": round(float(x), 2), "y": round(float(y), 2),
                          "x2": round(float(x if x2 is None else x2), 2), "y2": round(float(y if y2 is None else y2), 2),
                          "fill": fill, "stroke": stroke, "sw": float(sw), "text": text, "size": float(size),
                          "align": align, "weight": weight, "shape": shape, "tip": tip})

    def box(self, x, y, x2, y2, fill, stroke="transparent", sw=0.0):
        self._add("box", x, y, x2, y2, fill, stroke, sw)

    def bar(self, x, y, x2, y2, fill, tip=""):  # vertical bar from y (top) to y2 (baseline), top corners rounded
        self._add("bar", x, y, x2, y2, fill, tip=tip)

    def seg(self, x, y, x2, y2, fill, tip=""):  # square-cornered rectangle (stacked segments, legend swatches)
        self._add("seg", x, y, x2, y2, fill, tip=tip)

    def line(self, x, y, x2, y2, color=RULE, width=1.0, dash=False):
        self._add("dash" if dash else "line", x, y, x2, y2, stroke=color, sw=width)

    def head(self, x, y, direction, color=INK2, size=70):
        self._add("head", x, y, fill=color, size=size, shape=f"triangle-{direction}")

    def dot(self, x, y, color, size=60, tip=""):
        self._add("dot", x, y, fill=color, size=size, tip=tip)

    def text(self, x, y, s, size=13.0, color=INK, align="left", weight="normal", lh=None):
        """Text centered vertically on y; a multi-line string becomes one row per line, lh apart."""
        lh = lh or round(size * 1.32, 1)
        for i, line in enumerate(str(s).split("\n")):
            self._add("text", x, y + i * lh, fill=color, text=line, size=size, align=align, weight=weight)

    def arrow(self, pts, color=INK2, width=1.4):
        """A polyline through pts (horizontal and vertical segments) with a head at the last point."""
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            self.line(x1, y1, x2, y2, color, width)
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        d = ("right" if x2 > x1 else "left") if abs(x2 - x1) >= abs(y2 - y1) else ("down" if y2 > y1 else "up")
        self.head(x2, y2, d, color)

    def table(self) -> list[list]:
        return [[r[c] for c in COLUMNS] for r in self.rows]


# ---------- building blocks ----------

def legend(f: Fig, x, y, items, size=12.5):
    for label, color in items:
        f.seg(x, y - 6, x + 12, y + 6, color)
        f.text(x + 18, y, label, size=size, color=INK2)
        x += 18 + tw(label, size) + 22


def vbars(f: Fig, x, y, w, h, cats, series, val, fmt, *, title=None, vmax=None, show_legend=True):
    """Grouped vertical bars: cats along x, series [(name, color)] side by side, value labels on top."""
    top = y
    if title:
        f.text(x, top + 9, title, size=14, weight="bold")
        top += 28
    if show_legend:
        legend(f, x, top + 8, series)
        top += 26
    top += 20  # room for the value labels
    base = y + h - (36 if any("\n" in c for c in cats) else 22)
    vals = [v for v in val.values() if v is not None]
    vmax = vmax or max(vals) * 1.05
    n, gw = len(series), w / len(cats)
    bw = min(58.0, (gw * 0.74 - 2 * (n - 1)) / n)
    for i, c in enumerate(cats):
        cx = x + gw * (i + 0.5)
        x0 = cx - (n * bw + 2 * (n - 1)) / 2
        for j, (name, color) in enumerate(series):
            v = val.get((c, name))
            if v is None:
                continue
            bx, bh = x0 + j * (bw + 2), (base - top) * v / vmax
            f.bar(bx, base - bh, bx + bw, base, color, tip=f"{name} · {c.replace(chr(10), ' ')}: {fmt(v)}")
            f.text(bx + bw / 2, base - bh - 9, fmt(v), size=12 if n < 4 else 11, align="center")
        f.text(cx, base + 13, c, size=12.5, color=INK2, align="center")
    f.line(x, base, x + w, base, RULE, 1)


def hbars(f: Fig, x, y, w, labels, values, colors, fmt, *, title=None, label_w=0, row_h=30, vmax=None):
    """One horizontal bar per label (labels drawn only when label_w > 0), value at the bar's end."""
    top = y
    if title:
        f.text(x, top + 9, title, size=13.5, weight="bold")
        top += 28
    vmax = vmax or max(values) * 1.18
    for i, (lab, v, c) in enumerate(zip(labels, values, colors)):
        cy = top + i * row_h + row_h / 2
        if label_w:
            f.text(x + label_w - 12, cy, lab, size=12.5, color=INK2, align="right")
        bx = x + label_w
        bl = (w - label_w) * v / vmax
        f.seg(bx, cy - row_h * 0.32, bx + max(bl, 1.5), cy + row_h * 0.32, c, tip=f"{lab}: {fmt(v)}")
        f.text(bx + bl + 6, cy, fmt(v), size=12, align="left")
    f.line(x + label_w, top, x + label_w, top + len(labels) * row_h, RULE, 1)


def tile(f: Fig, x, y, w, h, big, caption, fill, big_color, cap_color=WHITE):
    f.box(x, y, x + w, y + h, fill)
    f.text(x + w / 2, y + h * 0.42, big, size=30, weight="bold", color=big_color, align="center")
    f.text(x + w / 2, y + h * 0.74, caption, size=12.5, color=cap_color, align="center")


def column(f: Fig, x, y, w, h, title, subtitle=""):
    f.box(x, y, x + w, y + h, PANEL)
    f.text(x + 14, y + 20, title, size=15, weight="bold")
    if subtitle:
        f.text(x + 14, y + 40, subtitle, size=11.5, color=INK2)


def card(f: Fig, x, y, w, h, title, body, hilite=False):
    f.box(x, y, x + w, y + h, HILITE if hilite else WHITE, HILITE if hilite else EDGE, 1.2)
    f.text(x + 12, y + 18, title, size=13.5, weight="bold", color=WHITE if hilite else ON)
    if body:
        f.text(x + 12, y + 39, body, size=12, color=WHITE if hilite else INK2, lh=16.5)


def flowbox(f: Fig, x, y, w, h, title, body=""):
    f.box(x, y, x + w, y + h, WHITE, EDGE, 1.2)
    f.text(x + 12, y + 18, title, size=13.5, weight="bold", color=ON)
    if body:
        f.text(x + 12, y + 40, body, size=12, color=INK2, lh=16.5)


# ---------- diagrams ----------

def fig_inference() -> Fig:
    f = Fig(1000, 560)
    cols = [(0, "Mac (the live demo)", "evaluations run the same agent on the GPU VM"),
            (341, "GPU VM · 1 × H200 (141 GB)", "external GPU vendor · vLLM 0.34 (OpenAI API)"),
            (682, "CoreWeave Forge (W&B)", "project ronantakizawa-demo/ja-text2sql")]
    for x, t, s in cols:
        column(f, x, 0, 318, 446, t, s)
    a, b, c, cw = 12, 353, 694, 294
    card(f, a, 58, cw, 66, "① Console (app/console.py)", "a question in Japanese → an answer,\nor 「担当者に確認します」")
    card(f, a, 138, cw, 136, "② Agent: SqlAgent (weave.Model)",
         "prompt + 6-line glossary (年度, 四半期, 令和)\n3 samples in parallel, ≤ 10 tool steps each\n"
         "③ vote: share of samples with the same rows\n④ 年度 guardrail (a Weave scorer)\n⑤ decide(): answer or escalate",
         hilite=True)
    card(f, a, 288, cw, 66, "SQLite tools, read-only", "list_tables · get_schema · run_sql\n10 s limit, 200 rows, writes denied")
    card(f, a, 366, cw, 66, "SSH tunnel (selfhosted/demo.sh)", "localhost:8001 and :8002 → the VM;\nno public ports")
    card(f, b, 58, cw, 96, "vLLM :8002 · Qwen3.8-27B + LoRA",
         "fine-tuned: the LoRA loaded under its W&B\nartifact name · thinking off · 32k context\n"
         "27B params, 50 GiB · qwen3_coder parser", hilite=True)
    card(f, b, 168, cw, 96, "vLLM :8001 · gpt-oss-120b (baseline)",
         "117B parameters (5.1B active per token)\n~65 GB of weights · 32k context\nopenai tool parser")
    card(f, b, 278, cw, 154, "Why one GPU",
         "both models fit one H200, so the\ncomparison runs on the same hardware;\nthe data stays on the VM and the Mac\n"
         "(no third-party API)\n\n$5.40 per GPU-hour on demand;\nstopped when idle")
    card(f, c, 58, cw, 96, "⑥ Weave traces",
         "draft_answer op → each model call →\neach execute_tool span (SQL, rows, errors);\n"
         "the guardrail verdict is stored on the call")
    card(f, c, 168, cw, 80, "Weave evaluations",
         "EvaluationLogger: 117 questions × 3 runs,\n5 scorers; each row links to its trace")
    card(f, c, 262, cw, 80, "W&B runs + Automations", "biz/ metrics per evaluation run;\n8 regression gates prompt ARIA")
    card(f, c, 356, cw, 76, "W&B Report", "the deploy decision and its evidence,\nbuilt from code")
    f.arrow([(a + cw / 2, 124), (a + cw / 2, 137)])
    f.arrow([(a + cw / 2, 274), (a + cw / 2, 287)])
    f.arrow([(a + cw, 194), (330, 194), (330, 106), (b - 1, 106)], HILITE, 1.8)
    f.box(0, 460, 1000, 556, WHITE, EDGE, 1.2)
    f.text(14, 480, "How one question runs", size=13.5, weight="bold", color=ON)
    f.text(14, 503, "① console → ② the agent sends the question 3 times to the fine-tuned 27B over the tunnel; each "
           "sample calls the SQLite tools until it writes a final query\n→ ③ vote → ④ the 年度 guardrail checks the "
           "dates → ⑤ answer, or hand to an analyst with the reason → ⑥ every step lands in one Weave trace.",
           size=12.5, color=INK2, lh=19)
    return f


def fig_training() -> Fig:
    """The training job on CoreWeave Serverless SFT (scripts/train_sft_serverless.py), where its outputs go, and how the
    LoRA is evaluated: W&B Inference serves it by its artifact name to the agent running on the Mac."""
    f = Fig(1000, 590)
    column(f, 0, 0, 268, 450, "Our side", "the Mac submits and evaluates")
    column(f, 286, 0, 400, 450, "CoreWeave Serverless", "training and inference APIs · it runs the GPUs")
    column(f, 704, 0, 296, 450, "CoreWeave Forge (W&B)", "Artifacts, runs and evaluations, linked by lineage")
    a, aw, b, bw, c, cw = 12, 244, 298, 376, 716, 272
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
    f.arrow([(a + aw, 100), (b - 1, 100)])
    f.arrow([(c, 98), (b + bw + 1, 98)], HILITE, 1.8)
    f.arrow([(b + bw, 200), (c - 1, 200)])
    f.arrow([(b + bw, 276), (c - 1, 276)])
    # ④ → ⑤: W&B Inference loads the LoRA by name; ⑤ → ⑥: the agent on the Mac calls it; ⑥ → ⑦ crosses below ⑤
    f.arrow([(c, 316), (695, 316), (695, 337), (b + bw + 1, 337)])
    f.arrow([(b, 337), (a + aw + 1, 337)])
    f.arrow([(a + aw, 404), (c - 1, 404)])
    f.text(b + bw / 2, 391, "evaluations: scores and traces", size=11.5, color=MUTED, align="center")
    f.box(0, 466, 1000, 582, WHITE, EDGE, 1.2)
    f.text(14, 486, "How the training job runs", size=13.5, weight="bold", color=ON)
    f.text(14, 509, "① the Mac registers the model and submits the job → ② the job reads sft-mix-v3.1 (lineage) → ③ "
           "CoreWeave trains the LoRA on one GPU,\nlogging every step to the W&B run → ④ the LoRA is saved as a model "
           "Artifact → ⑤ W&B Inference serves it by that name →\n⑥ run_eval.py on the Mac evaluates it → ⑦ the "
           "evaluations land in Weave, each listing the LoRA and its test set as inputs.", size=12.5, color=INK2,
           lh=19)
    return f


def fig_records() -> Fig:
    f = Fig(1000, 300)
    flowbox(f, 0, 0, 270, 130, "Sources",
            "Spider 6,997 (MultiSpider's human\nJapanese) · BIRD 7,896 (our Japanese)\n· calendar examples 830\n"
            "· 42 targeted examples × 5 = 210")
    flowbox(f, 0, 190, 270, 96, "Artifact: sft-mix-v3.1",
            "the training data: 15,933\ntool-calling conversations, every\ngold query executed")
    f.box(320, 0, 650, 292, HILITE)
    f.text(338, 24, "Serverless SFT run (W&B run)", size=15, weight="bold", color=WHITE)
    f.text(338, 48, f"{TRAINING_RUN} · CoreWeave Serverless SFT", size=11.5, color=PALE)
    f.text(338, 78, "Qwen3.8-27B (bf16, frozen) + a LoRA\n(rank 8, alpha 32), on one GPU\n\nconfig: base model, batch 4, "
           "peak lr\n2e-4, cosine, 10% warm-up, 1 epoch,\nloss on every assistant turn, git\n\nevery step: loss, learning "
           "rate, grad\nnorm, tokens, tokens/s, peak memory\n\nsystem: GPU use, power and memory", size=12.5,
           color=WHITE, lh=17.5)
    flowbox(f, 700, 0, 300, 112, "Artifact: the LoRA (model)",
            "ja-sql-qwen38-27b:step1, the end of the\nepoch; vLLM loads it by that name, and\n"
            "lineage shows the data and run behind it")
    flowbox(f, 700, 170, 300, 112, "Evaluation (Weave)",
            "served with vLLM, glossary on: the factory\ntest (117 × 3 runs), a probe of 27 new\n"
            "phrasings (× 3) and three unseen databases")
    f.arrow([(135, 130), (135, 189)])
    f.arrow([(270, 238), (319, 238)], HILITE, 1.8)
    f.arrow([(650, 56), (699, 56)])
    f.arrow([(850, 112), (850, 169)])
    return f


def fig_agreement() -> Fig:
    f = Fig(1000, 150)
    rows = [("all 3 agree", ["842", "842", "842"], "answer", HILITE, WHITE),
            ("they disagree", ["842", "907", "842"], "「担当者に確認します」 (hand to an analyst)", ESCALATED, INK)]
    for i, (label, vals, outcome, fill, ink) in enumerate(rows):
        y = 14 + i * 68
        f.text(0, y + 22, label, size=14, weight="bold")
        for j, v in enumerate(vals):
            x = 150 + j * 92
            odd = v != vals[0]
            f.box(x, y, x + 80, y + 44, ODD if odd else WHITE, WRONG if odd else EDGE, 1.4)
            f.text(x + 40, y + 22, v, size=16, weight="bold", align="center", color=WRONG if odd else INK)
        f.arrow([(434, y + 22), (488, y + 22)])
        f.box(494, y, 494 + 22 + 1.2 * tw(outcome, 14), y + 44, fill)  # tw() underestimates bold text
        f.text(505, y + 22, outcome, size=14, weight="bold", color=ink)
    return f


def fig_guardrail() -> Fig:
    f = Fig(1000, 372)
    steps = [("The question", "「2025年度の不良数は？」\n2025年度 = April 2025 to March 2026", WHITE, EDGE, ON, INK2),
             ("All 3 samples agree", "BETWEEN '2025-01-01'\n    AND '2025-12-31'\nconfidence 1.0: it would go out", WHITE, EDGE,
              ON, INK2),
             ("The 年度 guardrail", "expects 2025-04-01 → 2026-03-31\nthe SQL's range doesn't match", WHITE, EDGE, ON, INK2),
             ("Mismatch → escalate", "the answer goes to an analyst,\nwith the reason", HILITE, HILITE, WHITE, WHITE)]
    for i, (t, body, fill, stroke, tc, bc) in enumerate(steps):
        x = i * 254
        f.box(x, 0, x + 238, 98, fill, stroke, 1.2)
        f.text(x + 12, 20, t, size=13.5, weight="bold", color=tc)
        f.text(x + 12, 44, body, size=12, color=bc, lh=17)
        if i < 3:
            f.arrow([(x + 238, 49), (x + 253, 49)])
    f.text(0, 132, "What the guardrail expects", size=14, weight="bold")
    rows = [("2025年度", "2025-04-01 → 2026-03-31"), ("2025年度上期 / 下期", "2025-04-01 → 09-30 / 2025-10-01 → 2026-03-31"),
            ("2025年度第4四半期", "2026-01-01 → 2026-03-31"), ("令和7年6月", "2025-06-01 → 2025-06-30"),
            ("2025年 (no 年度)", "2025-01-01 → 2025-12-31")]
    top, rh = 152, 34
    f.seg(0, top, 1000, top + rh, NAVY)
    f.text(16, top + rh / 2, "The question says", size=12.5, weight="bold", color=WHITE)
    f.text(316, top + rh / 2, "The SQL must cover", size=12.5, weight="bold", color=WHITE)
    for i, (q, r) in enumerate(rows):
        y = top + rh * (i + 1)
        f.seg(0, y, 1000, y + rh, PANEL if i % 2 == 0 else WHITE)
        f.text(16, y + rh / 2, q, size=13.5)
        f.text(316, y + rh / 2, r, size=13.5)
    f.line(0, top + rh * 6, 1000, top + rh * 6, EDGE, 1)
    return f


def fig_loop() -> Fig:
    f = Fig(1000, 296)
    stages = [("Run", "W&B Inference", "open models, per token",
               "the agent: tool calls,\n3 samples a question\nthe fine-tuned 27B and\ngpt-oss-120b"),
              ("Observe", "W&B Weave", "traces, scorers, guardrails",
               "every answer and tool\ncall traced\n年度 verdict on every trace"),
              ("Curate", "W&B Artifacts", "datasets with lineage",
               "failure rows → 42 targeted\nexamples in the training\ndata (sft-mix-v3.1)"),
              ("Improve", "Serverless SFT", "training runs in W&B Models",
               "the LoRA training run:\nloss, tokens/s, memory\nLoRA logged as a model\nArtifact"),
              ("Evaluate", "Weave, Report", "release gates on your data",
               "evaluations, paired tests\nthe model chosen, the\ndecision in a Report")]
    w, gap = 184, 20
    for i, (stage, product, sub, body) in enumerate(stages):
        x = i * (w + gap)
        f.box(x, 0, x + w, 44, NAVY)
        f.text(x + w / 2, 22, stage, size=17, weight="bold", color=SKY, align="center")
        f.box(x, 52, x + w, 104, HILITE)
        f.text(x + w / 2, 70, product, size=13.5, weight="bold", color=WHITE, align="center")
        f.text(x + w / 2, 90, sub, size=11, color=PALE, align="center")
        f.box(x, 112, x + w, 236, PANEL)
        f.text(x + 10, 132, body, size=12, color=INK2, lh=17)
        if i < 4:
            f.arrow([(x + w + 3, 22), (x + w + gap - 3, 22)], INK, 1.6)
    f.arrow([(w * 4 + gap * 4 + w / 2, 236), (w * 4 + gap * 4 + w / 2, 262), (w / 2, 262), (w / 2, 238)], INK, 1.6)
    f.text(500, 278, "repeat: the evaluation picks what ships and what to fix next", size=12.5, color=INK2,
           align="center")
    return f


# ---------- charts (numbers from the logged results) ----------

def pct(v: float) -> str:
    return f"{v:.1f}%"


def fig_bakeoff(d: dict) -> Fig:
    f = Fig(1000, 170)
    names = ["Qingqiu-MT-9B (chosen)", "gpt-oss-120b", "Lumen"]
    s = d["bakeoff"]
    vals = [s[k]["values_kept"] for k in ("qingqiu", "gpt-oss", "lumen")]
    f.text(0, 9, "Database values kept in the translation (decides the winner)", size=14, weight="bold")
    hbars(f, 0, 26, 640, names, vals, [V31, OFF, OFF], pct, label_w=200, row_h=40, vmax=100)
    f.text(680, 9, "Quality (close for all three)", size=14, weight="bold")
    for i, k in enumerate(("qingqiu", "gpt-oss", "lumen")):
        f.text(680, 26 + i * 40 + 20, f"COMET {s[k]['comet']:.3f} · chrF {s[k]['chrf']:.1f}", size=13, color=INK2)
    return f


def wall(seconds: float) -> str:
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m:02d} min"


def fig_training_run(r: dict | None) -> Fig:
    """The training run's headline numbers, from its per-step history (training_run())."""
    f = Fig(1000, 180)
    if not r:
        f.text(500, 90, "the training run: not fetched (run with W&B access)", size=13, color=MUTED, align="center")
        return f
    tiles = [(f"{r['steps']:,}", "training steps", f"1 epoch · {wall(r['wall_s'])} on one GPU"),
             (f"{r['loss_start']:.3f} → {r['loss_end']:.3f}", "training loss", "first 10 → last 100 steps"),
             (f"{r['tokens_s']:,.0f}", "tokens/s", f"median · {r['tokens'] / 1e6:.1f}M tokens in all"),
             (f"{r['peak_mem_gib']:.1f} GiB", "peak memory",
              f"GPU {r['gpu_util']:.0f}% busy (median)" if r.get("gpu_util") is not None else "max over the steps")]
    for i, (big, cap, sub) in enumerate(tiles):
        x = i * 255
        f.box(x, 0, x + 235, 170, NAVY)
        f.text(x + 117.5, 56, big, size=34 if len(big) <= 9 else 27, weight="bold", color=SKY, align="center")
        f.text(x + 117.5, 106, cap, size=16, weight="bold", color=WHITE, align="center")
        f.text(x + 117.5, 136, sub, size=13.5, color=PALE, align="center")
    return f


def fig_benchmark(d: dict) -> Fig:
    f = Fig(1000, 268)
    segs = [("safe automation", V31), ("wrong", WRONG), ("escalated to an analyst", ESCALATED)]
    legend(f, 236, 10, segs)
    label_w, top, rh = 236, 36, 54
    for i, (name, m) in enumerate(d["benchmark"]):
        y = top + i * rh
        f.text(label_w - 14, y + rh / 2 - 6, name, size=13, align="right", weight="bold" if i == 0 else "normal")
        x = label_w
        for (seg, color), v in zip(segs, (m["auto"], m["wrong"], m["esc"])):
            sw = (1000 - label_w) * v / 100
            if sw > 0:
                f.seg(x, y + 6, x + max(sw - 2, 1), y + rh - 18, color, tip=f"{name} · {seg}: {pct(v)}")
                if sw > 60:
                    f.text(x + 10, y + rh / 2 - 6, pct(v), size=13, weight="bold",
                           color=WHITE if color == V31 else INK)
            x += sw
        f.text(label_w + 2, y + rh - 8, f"wrong {pct(m['wrong'])}", size=11, color=MUTED)
    return f


def fig_factory_runs(d: dict) -> Fig:
    f = Fig(1000, 300)
    cats = ["run 1", "run 2", "run 3", "mean"]
    series = [(N31, V31), (NBIG, BIG)]
    val = {}
    for name, key in ((N31, "v31"), (NBIG, "big")):
        runs = d["acc_runs"][key]
        for c, v in zip(cats, runs + [sum(runs) / 3]):
            val[(c, name)] = v
    vbars(f, 0, 0, 1000, 300, cats, series, val, pct, vmax=100,
          title="Factory test: execution accuracy (117 questions per run)")
    return f


def fig_unseen(d: dict) -> Fig:
    f = Fig(1000, 320)
    cats = ["Manufacturing (560)", "Spider dev (981)", "BIRD dev (1,480)"]
    keys = ["manufacturing_ja", "spider_dev_ja", "bird_dev_ja"]
    series = [(NBASE, BASE), (N31, V31), (NBIG, BIG)]
    val = {(c, name): d["unseen"][k][m] for c, k in zip(cats, keys) for name, m in zip(
        [s[0] for s in series], ("base", "v31", "big"))}
    vbars(f, 0, 0, 1000, 320, cats, series, val, pct, vmax=100,
          title="Lenient execution accuracy on databases never seen in training (all with the glossary)")
    return f


def fig_safe_runs(d: dict) -> Fig:
    f = Fig(1000, 290)
    cats = ["run 1", "run 2", "run 3"]
    series = [(N31, V31), (NBIG, BIG)]
    val = {(c, name): d["safe_runs"][key][i] for i, c in enumerate(cats) for name, key in ((N31, "v31"), (NBIG, "big"))}
    vbars(f, 0, 0, 1000, 290, cats, series, val, pct, vmax=100,
          title="Answered automatically and correctly, at most 1% wrong (factory test, 117 questions)")
    return f


def fig_glossary(d: dict) -> Fig:
    f = Fig(1000, 320)
    g = d["glossary"]
    cats = ["年度\n(fiscal yr)", "四半期\n(quarter)", "上期/下期\n(half yr)", "令和\n(era)", "calendar\nyear", "rate",
            "top-3"]
    keys = ["fiscal_year", "quarter", "half_year", "reiwa", "calendar_year", "rate", "topk"]
    series = [("no glossary", OFF), ("with the glossary", ON)]
    val = {(c, s): g["by_category"][s][k] for c, k in zip(cats, keys) for s, _ in series}
    vbars(f, 0, 0, 690, 320, cats, series, val, lambda v: f"{v:.0f}%", vmax=100,
          title="gpt-oss-120b accuracy by category (first run of each)")
    p = f"{g['p']:.0e}".replace("e-0", "e-")
    tile(f, 724, 16, 276, 110, f"{g['acc'][0]:.1f}% → {g['acc'][1]:.1f}%",
         f"overall accuracy (+{g['acc'][1] - g['acc'][0]:.1f} points)\nMcNemar p = {p}", NAVY, SKY)
    tile(f, 724, 138, 276, 110, f"{g['safe'][0]:.1f}% → {g['safe'][1]:.1f}%", "safe automation (guardrail on)",
         HILITE, WHITE)
    f.text(724, 268, "Most of the gain is 年度 and 四半期:\nwithout the glossary, 「2024年度」\nreads as the calendar year.",
           size=12.5, color=INK2, lh=18)
    return f


def fig_guard_effect(d: dict) -> Fig:
    f = Fig(1000, 300)
    cats = ["gpt-oss-120b\nno glossary", "gpt-oss-120b\n+ glossary", "fine-tuned 27B\n+ glossary"]
    keys = ["big0", "big", "v31"]
    series = [("confidence only", OFF), ("+ the guardrail", ON)]
    val = {(c, s): d["guard"]["auto"][k][i] for c, k in zip(cats, keys) for i, (s, _) in enumerate(series)}
    vbars(f, 0, 0, 600, 300, cats, series, val, pct, vmax=100, title="Safe automation at the 1% wrong limit")
    e = d["guard"]["effect"]
    labels = ["prevented", "false alarms", "missed\n(other cause)"]
    val2 = {(c, "answers"): e[k] for c, k in zip(labels, ("prevented", "false_alarms", "missed"))}
    vbars(f, 650, 0, 350, 300, labels, [("answers", ON)], val2, lambda v: f"{v:.0f}",
          vmax=max(e.values()) * 1.25 or 1, show_legend=False, title="Agreed answers the guardrail blocked")
    return f


def fig_cost(d: dict) -> Fig:
    """AI cost per question at W&B Inference list prices: each model's measured tokens on the factory test × its price
    (a trained LoRA is billed as its base model)."""
    f = Fig(1000, 210)
    c, p = d["cost"], d["prices"]
    keys = [("big", NBIG, BIG), ("v31", N31, V31), ("base", NBASE, BASE)]
    hbars(f, 0, 0, 640, [n for _, n, _ in keys], [c[k]["usd"] for k, _, _ in keys], [col for _, _, col in keys],
          lambda v: f"${v:.5f}", title="AI cost per question, 3 samples (W&B Inference list prices)", label_w=190,
          row_h=54)
    f.text(680, 9, "Price per 1M tokens, input / output", size=13.5, weight="bold")
    f.text(680, 40, f"{NBIG}: ${p['big'][0]:.2f} / ${p['big'][1]:.2f}", size=13, color=INK2)
    f.text(680, 64, f"Qwen3.8-27B (and its LoRA): ${p['27b'][0]:.2f} / ${p['27b'][1]:.2f}", size=13, color=INK2)
    f.text(680, 104, "Tokens per question (3 samples)", size=13.5, weight="bold")
    for i, (k, n, _) in enumerate(keys):
        f.text(680, 135 + i * 24, f"{n}: {c[k]['in'] / 1e3:.1f}k in, {c[k]['out'] / 1e3:.1f}k out", size=13,
               color=INK2)
    return f


def fig_cards(d: dict) -> Fig:
    f = Fig(1000, 200)
    c = d["cards"]
    cards = [(f"¥{c['escalated_1pct']:,.0f}", "per 1% escalated, a month",
              f"{c['q_per_pct']:.0f} questions × {c['minutes']:.0f} min"),
             (f"¥{c['wrong_1pct']:,.0f}", "per 1% wrong, a month", f"{c['q_per_pct']:.0f} × ¥{c['wrong_yen']:,.0f}"),
             (f"${c['ai_usd']:.2f}", f"AI cost of {c['questions']:,} questions", "gpt-oss-120b, 3 samples included")]
    for i, (big, cap, sub) in enumerate(cards):
        x = i * 340
        f.box(x, 0, x + 320, 190, NAVY)
        f.text(x + 160, 62, big, size=44, weight="bold", color=SKY, align="center")
        f.text(x + 160, 120, cap, size=19, weight="bold", color=WHITE, align="center")
        f.text(x + 160, 154, sub, size=16, color=PALE, align="center")
    return f


def numbers(results: Path = RESULTS) -> dict:
    """Every number the charts show, from the logged results."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from ja_sql.business import guard_effect, load_assumptions, summarize
    from ja_sql.stats import mcnemar_exact

    a = load_assumptions(ROOT / "business_assumptions.json")
    from ja_sql.models import load_prices, price_for

    s31, big, base, big0 = FT_RUNS, BIG_RUNS, BASE_RUNS, BIG0_RUNS
    runs = {k: [read_jsonl(results / f"{k}_t{t}.jsonl") for t in range(3)] for k in (s31, big, base)}
    runs[big0] = [read_jsonl(results / f"{big0}_t0.jsonl")]

    def acc(recs):
        return 100 * sum(r["correct"] for r in recs) / len(recs)

    def chosen(recs, guard="mismatch"):
        return summarize(recs, a, guard=guard)["chosen"]

    def mean(xs):
        return sum(xs) / len(xs)

    d = {"benchmark": []}
    for name, k in (("gpt-oss-120b + glossary", big), ("gpt-oss-120b, no glossary", big0),
                    ("fine-tuned 27B + glossary", s31), ("27B, not fine-tuned, + glossary", base)):
        cs = [chosen(r) for r in runs[k]]
        d["benchmark"].append((name, {"auto": mean([100 * c["automation_rate"] for c in cs]),
                                      "wrong": mean([100 * c["wrong_rate"] for c in cs]),
                                      "esc": mean([100 * c["escalation_rate"] for c in cs])}))
    d["acc_runs"] = {"v31": [acc(r) for r in runs[s31]], "big": [acc(r) for r in runs[big]]}
    d["safe_runs"] = {k: [100 * chosen(r)["automation_rate"] for r in runs[m]] for k, m in (("v31", s31), ("big", big))}
    d["unseen"] = {split: {key: acc(read_jsonl(results / "lenient" / f"{m}-{split}_t0.jsonl"))
                           for key, m in (("base", base), ("v31", s31), ("big", big))}
                   for split in ("manufacturing_ja", "spider_dev_ja", "bird_dev_ja")}
    g0, g1 = runs[big0][0], runs[big][0]
    by = {}
    for label, recs in (("no glossary", g0), ("with the glossary", g1)):
        cat: dict[str, list] = {}
        for r in recs:
            cat.setdefault(r["category"], []).append(r["correct"])
        by[label] = {k: 100 * sum(v) / len(v) for k, v in cat.items()}
    ids = sorted(r["id"] for r in g0)
    c0, c1 = {r["id"]: r["correct"] for r in g0}, {r["id"]: r["correct"] for r in g1}
    d["glossary"] = {"by_category": by, "acc": (acc(g0), acc(g1)),
                     "safe": (100 * chosen(g0)["automation_rate"], 100 * chosen(g1)["automation_rate"]),
                     "p": mcnemar_exact([c0[i] for i in ids], [c1[i] for i in ids])["p_value"]}
    effect = {"prevented": 0, "false_alarms": 0, "missed": 0}
    auto = {}
    for key, k in (("big0", big0), ("big", big), ("v31", s31)):
        off = mean([100 * chosen(r, "off")["automation_rate"] for r in runs[k]])
        on = mean([100 * chosen(r)["automation_rate"] for r in runs[k]])
        auto[key] = (off, on)
        for r in runs[k]:
            c = chosen(r)
            if c["meets_target"]:
                e = guard_effect(r, threshold=c["threshold"], guard="mismatch")
                for x in effect:
                    effect[x] += e[x]
    d["guard"] = {"auto": auto, "effect": effect}
    d["bakeoff"] = {k: {"values_kept": 100 * v["values_kept"], "comet": v["comet"], "chrf": v["chrf"]}
                    for k, v in json.loads((results / "translate" / "bakeoff.json").read_text())["systems"].items()}
    # AI cost per question at W&B Inference list prices: each record's cost_usd is its tokens (3 samples) × the price
    # (run_eval.py; a trained LoRA is priced as its base model)
    d["cost"] = {key: {"usd": mean([x["cost_usd"] for r in runs[k] for x in r]),
                       "in": mean([x["input_tokens"] for r in runs[k] for x in r]),
                       "out": mean([x["output_tokens"] for r in runs[k] for x in r])}
                 for key, k in (("big", big), ("v31", s31), ("base", base))}
    prices = load_prices()
    d["prices"] = {"big": price_for("openai/gpt-oss-120b", prices), "27b": price_for("Qwen/Qwen3.8-27B", prices)}
    q, minutes, wrong_yen = a["questions_per_month"], a["analyst_minutes_per_question"], a["cost_per_wrong_answer_yen"]
    per_pct = q / 100
    d["cards"] = {"questions": q, "minutes": minutes, "q_per_pct": per_pct, "wrong_yen": wrong_yen,
                  "escalated_1pct": per_pct * minutes / 60 * a["analyst_yen_per_hour"],
                  "wrong_1pct": per_pct * wrong_yen, "ai_usd": d["cost"]["big"]["usd"] * q}
    tr = results / "training_run.json"
    d["training_run"] = json.loads(tr.read_text()) if tr.exists() else None
    return d


def training_run(api, entity: str, project: str) -> dict:
    """The fine-tuned model's training run (TRAINING_RUN, CoreWeave Serverless SFT) from its per-step history: steps,
    time from submission to the first step and from the first step to the last, the loss at the start and at the end,
    tokens, median tokens/s and peak memory; the GPU's median utilization and power from the run's system metrics;
    the LoRA's rank and alpha from its Artifact."""
    from datetime import datetime

    r = api.run(f"{entity}/{project}/{TRAINING_RUN}")
    keys = ["sft/gradient_step", "sft/loss/train", "sft/throughput/train_logical_tok_per_s",
            "sft/data/gradient_step_nonpadding_logical_tokens", "sft/data/gradient_step_loss_bearing_tokens",
            "sft/pipeline/peak_memory_bytes", "_timestamp"]
    # one row per step; the last row holds the run's averages (train/*) and no step, so it is left out
    steps = sorted((h for h in r.scan_history(keys=keys) if h.get("sft/gradient_step") is not None),
                   key=lambda h: h["sft/gradient_step"])
    loss = [h["sft/loss/train"] for h in steps]
    tps = sorted(h["sft/throughput/train_logical_tok_per_s"] for h in steps)
    # GPU metrics are keyed by the worker that logged them; the training worker's series is the longest (a second
    # worker only uploaded the LoRA at the end)
    series: dict[str, list[float]] = {}
    for row in r.history(stream="system", pandas=False, samples=100_000):
        for k, v in row.items():
            if v is not None and re.match(r"system[./]gpu\.0\.(gpu|powerWatts)\b", k):
                series.setdefault(k, []).append(v)

    def gpu_median(metric: str) -> float | None:
        found = [v for k, v in series.items() if re.match(rf"system[./]gpu\.0\.{metric}\b", k)]
        return sorted(max(found, key=len))[len(max(found, key=len)) // 2] if found else None

    entry = api.artifact(f"{entity}/{project}/{TRAINING_LORA}", type="lora").get_entry("adapter_config.json")
    lora = json.loads(Path(entry.download(root=str(ROOT / "artifacts" / TRAINING_LORA))).read_text())
    submitted = datetime.fromisoformat(r.created_at.replace("Z", "+00:00")).timestamp()
    return {"id": r.id, "name": r.name, "base_model": r.config["base_model"], "steps": len(steps),
            "last_step": steps[-1]["sft/gradient_step"], "lora_r": lora["r"], "lora_alpha": lora["lora_alpha"],
            "to_first_step_s": steps[0]["_timestamp"] - submitted,
            "wall_s": steps[-1]["_timestamp"] - steps[0]["_timestamp"],
            "loss_start": sum(loss[:10]) / 10, "loss_end": sum(loss[-100:]) / 100, "tokens_s": tps[len(tps) // 2],
            "tokens": sum(h["sft/data/gradient_step_nonpadding_logical_tokens"] for h in steps),
            "loss_tokens": sum(h["sft/data/gradient_step_loss_bearing_tokens"] for h in steps),
            "peak_mem_gib": max(h["sft/pipeline/peak_memory_bytes"] for h in steps) / 2**30,
            "gpu_util": gpu_median("gpu"), "gpu_power_w": gpu_median("powerWatts")}


ROW_COLUMNS = ["turn", "role", "content"]  # a training row as a table, one line per turn


def conversation(row: dict) -> list[list]:
    """A training row as the model saw it, in order: its tool definitions, then every message in full, a tool call
    written as name(arguments)."""
    out = [[0, "tools", json.dumps(row["tools"], ensure_ascii=False)]]
    for m in row["messages"]:
        calls = [f'{c["function"]["name"]}({c["function"]["arguments"]})' for c in m.get("tool_calls") or []]
        out.append([len(out), m["role"], "\n".join(x for x in (m.get("content") or "", *calls) if x)])
    return out


def training_rows(path: Path | None = None) -> list[dict]:
    """Three rows of the training data as the model saw them, one each from Spider, BIRD and the calendar examples:
    the first of each source whose final query is short enough to read (at most 150 characters), and for the calendar
    examples one about 年度, what they teach. Each has its source, database, question and turns (conversation()).
    Empty without the local copy of the Artifact (artifacts/sft-mix-v3.1:v0, downloaded when publishing)."""
    path = path or ROOT / "artifacts" / f"{TRAINING_DATA}:v0" / "sft_mix_v31.jsonl"
    if not path.exists():
        return []
    picked: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["source"] not in ("spider", "bird", "calendar") or row["source"] in picked:
                continue
            msgs = row["messages"]
            calls = [tc["function"] for m in msgs if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
            sql = [json.loads(c["arguments"])["sql"] for c in calls if c["name"] == "run_sql"]
            question = next(m["content"] for m in msgs if m["role"] == "user")
            if not sql or len(sql[-1]) > 150 or (row["source"] == "calendar" and "年度" not in question):
                continue
            picked[row["source"]] = {"source": row["source"], "db": row["db_id"], "question": question,
                                     "turns": conversation(row)}
            if len(picked) == 3:
                break
    return [picked[k] for k in ("spider", "bird", "calendar")]


# ---------- registry, spec, preview ----------

# figure key -> (builder, takes the numbers?). Out of the report for now, and kept: fig_inference (its section was
# taken out) and fig_records (its section shows the training rows as W&B tables instead); to bring one back, add it
# here and to SIZES, and put chart("<key>") where it goes in build_deck_report.blocks().
FIGURES = {"fig_training": (fig_training, False),
           "fig_agreement": (fig_agreement, False), "fig_guardrail": (fig_guardrail, False),
           "fig_bakeoff": (fig_bakeoff, True),
           "fig_training_run": (lambda d: fig_training_run(d["training_run"]), True),
           "fig_benchmark": (fig_benchmark, True), "fig_factory_runs": (fig_factory_runs, True),
           "fig_unseen": (fig_unseen, True), "fig_safe_runs": (fig_safe_runs, True),
           "fig_glossary": (fig_glossary, True), "fig_guard_effect": (fig_guard_effect, True),
           "fig_cost": (fig_cost, True), "fig_cards": (fig_cards, True), "fig_loop": (fig_loop, False)}
# the figures' sizes, so the report can size its panels without the data
SIZES = {"fig_training": (1000, 590), "fig_agreement": (1000, 150),
         "fig_guardrail": (1000, 372), "fig_bakeoff": (1000, 170),
         "fig_training_run": (1000, 180), "fig_benchmark": (1000, 268), "fig_factory_runs": (1000, 300),
         "fig_unseen": (1000, 320), "fig_safe_runs": (1000, 290), "fig_glossary": (1000, 320),
         "fig_guard_effect": (1000, 300), "fig_cost": (1000, 210), "fig_cards": (1000, 200),
         "fig_loop": (1000, 296)}


def label_overflows(fig: Fig, width) -> list[str]:
    """The labels that leave the box they start in (or the figure, when in no box), given width(text, size, weight)
    in design units. One label past the figure's edge makes the renderer shrink the whole figure to fit it, and then
    text overflows everywhere."""
    boxes = [r for r in fig.rows if r["kind"] in ("box", "seg") and r["x2"] - r["x"] > 40]
    out = []
    for r in fig.rows:
        if r["kind"] != "text" or not r["text"].strip():
            continue
        w = width(r["text"], r["size"], r["weight"])
        x0 = {"left": r["x"], "center": r["x"] - w / 2, "right": r["x"] - w}[r["align"]]
        holders = [b for b in boxes
                   if b["x"] <= r["x"] <= b["x2"] and min(b["y"], b["y2"]) <= r["y"] <= max(b["y"], b["y2"])]
        box = min(holders, key=lambda b: (b["x2"] - b["x"]) * abs(b["y2"] - b["y"]), default=None)
        lo, hi = (box["x"] + 4, box["x2"] - 4) if box else (0, fig.w)
        if x0 < lo - 0.5 or x0 + w > hi + 0.5:
            out.append(r["text"])
    return out


def draw_all(d: dict) -> dict[str, Fig]:
    out = {}
    for key, (build, needs) in FIGURES.items():
        fig = build(d) if needs else build()
        assert (fig.w, fig.h) == SIZES[key], (key, fig.w, fig.h)
        out[key] = fig
    return out


def spec(values: list[dict] | None = None, width=None, height=None, font: str = FONT) -> dict:
    """The Vega-Lite spec that draws a figure's shapes. With values, a standalone spec for a local preview."""
    def fld(n):
        return n if values is not None else "${field:%s}" % n

    def raw(n, t="nominal"):  # the data value itself, through an identity scale; no legend
        if n in ("fill", "stroke"):
            scale = {"type": "ordinal", "domain": PALETTE, "range": PALETTE}
        elif n == "shape":
            scale = {"type": "ordinal", "domain": SHAPES, "range": SHAPES}
        else:  # sizes and widths, in px
            scale = {"type": "linear", "domain": [0, 1000], "range": [0, 1000], "zero": True, "nice": False}
        return {"field": fld(n), "type": t, "scale": scale, "legend": {"disable": True}}

    noaxis = {"labels": False, "ticks": False, "domain": False, "grid": False, "title": ""}

    pos = {"x": {"field": fld("x"), "type": "quantitative", "scale": {"nice": False, "zero": False}, "axis": noaxis},
           "y": {"field": fld("y"), "type": "quantitative", "scale": {"nice": False, "zero": False, "reverse": True},
                 "axis": noaxis}}
    span = {"x2": {"field": fld("x2")}, "y2": {"field": fld("y2")}}
    tip = {"tooltip": {"field": fld("tip"), "type": "nominal"}}

    def layer(test, mark, enc):
        return {"transform": [{"filter": test}], "mark": mark, "encoding": {**pos, **enc}}

    def kind(k):
        return f"datum['{fld('kind')}'] === '{k}'"

    layers = [layer(kind("frame"), {"type": "point", "opacity": 0}, {}),
              layer(kind("box"), {"type": "rect", "cornerRadius": 8},
                    {**span, "fill": raw("fill"), "stroke": raw("stroke"), "strokeWidth": raw("sw", "quantitative")}),
              layer(kind("bar"), {"type": "rect", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4},
                    {**span, "fill": raw("fill"), **tip}),
              layer(kind("seg"), {"type": "rect"}, {**span, "fill": raw("fill"), **tip}),
              layer(kind("line"), {"type": "rule"}, {**span, "color": raw("stroke"), "strokeWidth": raw("sw", "quantitative")}),
              layer(kind("dash"), {"type": "rule", "strokeDash": [5, 4]},
                    {**span, "color": raw("stroke"), "strokeWidth": raw("sw", "quantitative")}),
              layer(kind("head"), {"type": "point", "filled": True, "opacity": 1},
                    {"shape": raw("shape"), "size": raw("size", "quantitative"), "color": raw("fill")}),
              layer(kind("dot"), {"type": "point", "filled": True, "opacity": 1, "shape": "circle", "stroke": WHITE,
                                  "strokeWidth": 1.5},
                    {"size": raw("size", "quantitative"), "color": raw("fill"), **tip})]
    # font size: the design size × TEXT_SCALE through a plain scale; no expression over the view's size (see TEXT_SCALE)
    text_size = {"field": fld("size"), "type": "quantitative", "legend": {"disable": True},
                 "scale": {"type": "linear", "domain": [0, 1000], "range": [0, 1000 * TEXT_SCALE], "zero": True,
                           "nice": False}}
    for align in ("left", "center", "right"):
        for weight in ("normal", "bold"):
            test = f"{kind('text')} && datum['{fld('align')}'] === '{align}' && datum['{fld('weight')}'] === '{weight}'"
            layers.append(layer(test, {"type": "text", "align": align, "baseline": "middle", "fontWeight": weight},
                                {"text": {"field": fld("text"), "type": "nominal"}, "size": text_size,
                                 "color": raw("fill")}))
    return {"$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "data": {"name": "wandb"} if values is None else {"values": values},
            "width": width or "container", "height": height or "container",
            "autosize": {"type": "fit", "contains": "padding"}, "padding": 6,
            "config": {"view": {"stroke": "transparent"}, "font": font, "axis": {"disable": True},
                       "legend": {"disable": True}}, "layer": layers}


def dump(figs: dict[str, Fig], path: Path) -> None:
    path.write_text(json.dumps({k: {"w": f.w, "h": f.h, "rows": f.rows} for k, f in figs.items()}, ensure_ascii=False))


def preview(path: Path, out: Path, scale: float = 1.6) -> list[Path]:
    """Render dumped figures with the report's spec, to look at them before publishing. Needs vl-convert-python,
    which the project's environment doesn't include: `uv venv vlc && uv pip install --python vlc/bin/python
    vl-convert-python==1.8.0`, then `vlc/bin/python scripts/report_figures.py --render FIGS.json --out DIR`."""
    import vl_convert as vlc
    for d in ("/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts", "/usr/share/fonts"):
        if Path(d).exists():
            vlc.register_font_directory(d)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, fig in json.loads(path.read_text()).items():
        p = out / f"{key}.png"
        # As the report draws it: 900 px wide (TEXT_SCALE), the panel's height. Arial: the browser falls through FONT
        # to a sans font; Arial is a little wider than the report's, so text that fits here fits there
        p.write_bytes(vlc.vegalite_to_png(spec(fig["rows"], fig["w"] * TEXT_SCALE, fig["h"], font="Arial"),
                                          scale=scale))
        paths.append(p)
    return paths


if __name__ == "__main__":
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
