"""The W&B Report's figures, drawn by W&B itself rather than pasted in as screenshots.

A figure is a list of shapes in its own coordinates (x to the right, y down; 1 unit is about 1 px in a ~1,000 px
wide report panel): boxes, bars, lines, arrowheads, dots and text, one text row per line. Each figure is logged to
W&B as a wandb.Table and drawn by one Vega-Lite spec (spec(), saved in W&B as a custom-chart preset), so the same
shapes render identically in the report and in a local preview (preview(), vl-convert).

Charts are computed from the logged results (numbers()), diagrams are written out below. Colors follow the reference
data-viz palette, validated: the fine-tuned 4B, gpt-oss-120b and the untrained 4B keep one color each in every chart
(categorical slots 1-3); "setting off / on" comparisons of one model use a light/dark step of one hue (ordinal).
"""
import json
import re
from pathlib import Path

from _common import RESULTS, ROOT, read_jsonl

COLUMNS = ["kind", "x", "y", "x2", "y2", "fill", "stroke", "sw", "text", "size", "align", "weight", "shape", "tip",
           "fw", "fh"]  # fw, fh: the figure's design size, so text scales with the panel the figure is drawn in
FONT = "Source Sans Pro, Source Sans 3, Helvetica Neue, Helvetica, Arial, Hiragino Sans, sans-serif"
INK, INK2, MUTED, RULE, GRID, WHITE = "#0b0b0b", "#52514e", "#8a8985", "#c9c8c3", "#e9e8e4", "#ffffff"
V31, BIG, BASE = "#2a78d6", "#eb6834", "#1baf7a"  # fine-tuned 4B (v3.1), gpt-oss-120b, 4B not fine-tuned
OFF, ON = "#86b6ef", "#1c5cab"  # one model with a setting off / on (ordinal pair)
WRONG, ESCALATED = "#e34948", "#d6d5d0"
PANEL, EDGE, HILITE, NAVY, PALE = "#f1f5fc", "#b7d3f6", "#2a78d6", "#1d2733", "#cde2fb"
SKY, ODD = "#7fd3f7", "#fdecec"  # numbers on dark tiles; a sample that disagrees
KV_BIG = "#f5b39a"  # gpt-oss-120b's KV cache: its orange, lightened
# Every color a figure may use. The spec maps colors through this list one to one (no "scale": null, which the
# report renderer doesn't honor), so a color outside it would be remapped: tests check that none is.
PALETTE = sorted({INK, INK2, MUTED, RULE, GRID, WHITE, V31, BIG, BASE, OFF, ON, WRONG, ESCALATED, PANEL, EDGE, HILITE,
                  NAVY, PALE, SKY, ODD, KV_BIG, "transparent"})
SHAPES = ["circle", "triangle-down", "triangle-left", "triangle-right", "triangle-up"]
N31, NBIG, NBASE = "fine-tuned 4B (v3.1)", "gpt-oss-120b", "4B, not fine-tuned"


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
                          "align": align, "weight": weight, "shape": shape, "tip": tip,
                          "fw": float(self.w), "fh": float(self.h)})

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
            (341, "GPU VM · 1 × H200 (141 GB)", "an external GPU vendor · vLLM 0.34, OpenAI-compatible API"),
            (682, "CoreWeave Forge (W&B)", "project ronantakizawa-demo/ja-text2sql")]
    for x, t, s in cols:
        column(f, x, 0, 318, 446, t, s)
    a, b, c, cw = 12, 353, 694, 294
    card(f, a, 58, cw, 66, "① Console (app/console.py)", "a question in Japanese → an answer,\nor 「担当者に確認します」")
    card(f, a, 138, cw, 136, "② Agent: SqlAgent (weave.Model)",
         "prompt + the 6-line glossary (年度, 四半期, 令和)\n3 samples in parallel, ≤ 10 tool steps each\n"
         "③ vote: share of samples with the same rows\n④ 年度 guardrail (a Weave scorer)\n⑤ decide(): answer or escalate",
         hilite=True)
    card(f, a, 288, cw, 66, "SQLite tools, read-only", "list_tables · get_schema · run_sql\n10 s limit, 200 rows, writes denied")
    card(f, a, 366, cw, 66, "SSH tunnel (scripts/demo.sh)", "localhost:8001 and :8002 → the VM;\nno public ports")
    card(f, b, 58, cw, 96, "vLLM :8002 · Qwen3-4B + LoRA v3.1",
         "the fine-tuned model; adapter loaded at run time\n25% of GPU memory · 32k context · hermes parser\n"
         "4B parameters, ~8 GB of bf16 weights", hilite=True)
    card(f, b, 168, cw, 96, "vLLM :8001 · gpt-oss-120b (the baseline)",
         "60% of GPU memory · 32k context · openai parser\n117B parameters (5.1B active per token)\n~65 GB of weights")
    card(f, b, 278, cw, 154, "Why one GPU",
         "both models fit one H200, so the comparison\nruns on the same hardware, and the data never\n"
         "leaves the VM and the Mac (no third-party API)\n\n$5.40 per GPU-hour on demand;\nstopped when idle")
    card(f, c, 58, cw, 96, "⑥ Weave traces",
         "draft_answer op → each model call →\neach execute_tool span (SQL, rows, errors);\n"
         "the guardrail verdict is stored on the call")
    card(f, c, 168, cw, 80, "Weave evaluations",
         "EvaluationLogger: 117 factory questions × 3 runs,\n5 scorers; each row links to its trace")
    card(f, c, 262, cw, 80, "W&B runs + Automations", "biz/ metrics per evaluation run;\n8 regression gates prompt ARIA")
    card(f, c, 356, cw, 76, "W&B Report", "the deploy decision and its evidence,\nbuilt from code")
    f.arrow([(a + cw / 2, 124), (a + cw / 2, 137)])
    f.arrow([(a + cw / 2, 274), (a + cw / 2, 287)])
    f.arrow([(a + cw, 194), (330, 194), (330, 106), (b - 1, 106)], HILITE, 1.8)
    f.box(0, 460, 1000, 556, WHITE, EDGE, 1.2)
    f.text(14, 480, "How one question runs", size=13.5, weight="bold", color=ON)
    f.text(14, 503, "① console → ② the agent sends the question 3 times to the fine-tuned 4B over the tunnel; each "
           "sample calls the SQLite tools until it writes a final query\n→ ③ vote → ④ the 年度 guardrail checks the "
           "dates → ⑤ answer, or hand to an analyst with the reason → ⑥ every step lands in one Weave trace.",
           size=12.5, color=INK2, lh=19)
    return f


def fig_training() -> Fig:
    f = Fig(1000, 590)
    column(f, 0, 0, 268, 450, "Mac", "starts the job, then stops the VM")
    column(f, 286, 0, 400, 450, "GPU VM · 1 × H200 (141 GB)",
           "an external GPU vendor · torch 2.11 · Transformers 5.27 · PEFT 0.22")
    column(f, 704, 0, 296, 450, "CoreWeave Forge (W&B)", "Artifacts, runs and evaluations, linked by lineage")
    a, aw, b, bw, c, cw = 12, 244, 298, 376, 716, 272
    card(f, a, 58, aw, 96, "① rsync + start",
         "copy the repo (the VM has no GitHub\naccess), then ssh … nohup\npipeline_v31.sh (runs if the laptop sleeps)")
    card(f, a, 168, aw, 132, "⑥ watch_vm.sh",
         "polls the VM's log for V31_DONE,\ncopies the results back, then stops\nthe VM through the vendor's API\n"
         "(a guest shutdown keeps billing)")
    card(f, a, 314, aw, 112, "GPU telemetry",
         "export_gpu_telemetry.py forwards\nthe vendor's DCGM counters (SM and\ntensor-core activity, memory) into\n"
         "the same W&B project")
    card(f, b, 58, bw, 232, "③ train_sft_local.py: the v3.1 run",
         "base: Qwen3-4B-Instruct-2507 in bf16, frozen\nLoRA rank 8 (alpha 16, dropout 0.05) on every\n"
         "linear layer, fp32 adapter weights\n1 epoch · batch 4 · max 3,072 tokens\nexamples grouped by length\n"
         "no gradient checkpointing (activations kept)\nloss only on the assistant's turns\n"
         "validation every 250 steps;\ntokens/s, MFU and memory every step", hilite=True)
    card(f, b, 310, bw, 116, "⑤ serve and evaluate",
         "vLLM loads the new adapter next to the base model\nrun_eval.py: factory test × 3, probe × 3, three\n"
         "unseen databases (3,021 questions)\na trap prints V31_DONE even after a failure")
    card(f, c, 58, cw, 96, "② Artifact: sft-mix-v3.1",
         "15,933 examples; lineage from sft-mix-v3\nand the 42 targeted examples;\nuse_artifact: the run's input")
    card(f, c, 168, cw, 96, "W&B run: …-mix-v3.1-s0",
         "config: rank, seed, batch, git, packages\ncurves: training and validation loss\ntokens/s, MFU, memory, GPU metrics")
    card(f, c, 278, cw, 62, "④ Artifact: the adapter (model)", "LoRA weights; lineage: data → run → adapter")
    card(f, c, 354, cw, 72, "Weave evaluations + pipeline-results",
         "every score; all results versioned\nas one Artifact")
    f.arrow([(a + aw, 106), (b - 1, 106)])
    f.arrow([(c, 106), (b + bw + 1, 106)], HILITE, 1.8)
    f.arrow([(b + bw, 216), (c - 1, 216)])
    f.arrow([(b + bw, 262), (695, 262), (695, 309), (c - 1, 309)])
    f.arrow([(b + bw, 390), (c - 1, 390)])
    f.arrow([(b, 330), (277, 330), (277, 236), (a + aw + 1, 236)], MUTED)
    f.box(0, 466, 1000, 582, WHITE, EDGE, 1.2)
    f.text(14, 486, "How the training job runs", size=13.5, weight="bold", color=ON)
    f.text(14, 509, "① the Mac starts pipeline_v31.sh on the VM → ② it downloads sft-mix-v3.1 from W&B (lineage) → "
           "③ trains for 1 epoch, logging every step → ④ logs the adapter as a model\nArtifact → ⑤ serves it with "
           "vLLM and runs the evaluations into Weave → ⑥ V31_DONE: the Mac copies the results back and stops the VM.\n"
           "The whole job: ~1 GPU-hour, ~$6.", size=12.5, color=INK2, lh=19)
    return f


def fig_records() -> Fig:
    f = Fig(1000, 380)
    flowbox(f, 0, 0, 270, 96, "Public sources",
            "Spider 6,997 (MultiSpider's human\nJapanese) · BIRD 7,896 (our Japanese)\n· calendar examples 830")
    flowbox(f, 0, 140, 270, 80, "Artifact: sft-mix-v3", "15,723 tool-calling conversations;\nevery gold query executed")
    flowbox(f, 0, 264, 270, 80, "Artifact: sft-mix-v3.1", "lineage from sft-mix-v3; + 42 targeted\nexamples × 5 = 15,933")
    f.box(320, 0, 650, 344, HILITE)
    f.text(338, 24, "LoRA training run (W&B run)", size=15, weight="bold", color=WHITE)
    f.text(338, 48, "local-Qwen3-4B-Instruct-2507-r8-nockpt-mix-v3.1-s0", size=11.5, color=PALE)
    f.text(338, 78, "Qwen3-4B-Instruct-2507 on 1 × H200; bf16 base,\nfp32 LoRA weights\n\nconfig: LoRA rank 8 (alpha 16), "
           "seed 0, batch 4,\nmax length 3,072 tokens, 1 epoch, grouped by\nlength, no gradient checkpointing; git revision\n"
           "and package versions\n\ncurves: training loss; validation loss every\n250 steps\n\nefficiency: tokens/s, MFU "
           "(share of the GPU's\npeak FLOPs used), peak memory, GPU metrics", size=12.5, color=WHITE, lh=17.5)
    flowbox(f, 700, 0, 300, 112, "Artifact: the adapter (model)",
            "the LoRA weights from the end of the epoch;\nthe pipeline downloads them by run name,\n"
            "and lineage shows which data produced them")
    flowbox(f, 700, 170, 300, 112, "Evaluation (Weave)",
            "served with vLLM, glossary on: the factory\ntest (117 × 3 runs), a probe of 27 new\n"
            "phrasings (× 3) and three unseen databases")
    f.arrow([(135, 96), (135, 139)])
    f.arrow([(135, 220), (135, 263)])
    f.arrow([(270, 304), (296, 304), (296, 172), (319, 172)], HILITE, 1.8)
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
        f.box(494, y, 494 + 22 + tw(outcome, 14), y + 44, fill)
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
    stages = [("Run", "vLLM on an H200", "Forge connects to any cloud",
               "the agent: tool calls,\n3 samples a question\nthe fine-tuned 4B and\ngpt-oss-120b"),
              ("Observe", "W&B Weave", "traces, scorers, guardrails",
               "16,433 answers and\n201k tool calls traced\n年度 verdict on every trace"),
              ("Curate", "W&B Artifacts", "datasets with lineage",
               "failure rows → 42 targeted\nexamples\nsft-mix-v3 → sft-mix-v3.1"),
              ("Improve", "W&B Models", "training runs, GPU metrics",
               "the v3.1 LoRA run: loss,\ntokens/s, MFU\nadapter logged as a model\nArtifact"),
              ("Evaluate", "Weave, Report", "release gates on your data",
               "50 evaluations, paired tests\nthe model chosen, the\ndecision in a Report")]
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


def fig_training_runs(d: dict | None) -> Fig:
    f = Fig(1000, 268)
    if not d:
        f.text(500, 130, "training runs: not fetched (run with W&B access)", size=13, color=MUTED, align="center")
        return f
    labels = [r["label"] for r in d]
    colors = [V31 if r["label"].startswith("v3.1") else OFF for r in d]
    panels = [("Best validation loss", "best_loss", lambda v: f"{v:.4f}"),
              ("Tokens/s per GPU", "tokens_s", lambda v: f"{v:,.0f}"),
              ("MFU (median)", "mfu", lambda v: f"{100 * v:.1f}%")]
    label_w, row_h, top = 228, 36, 28
    for i, lab in enumerate(labels):
        f.text(label_w - 14, top + i * row_h + row_h / 2, lab, size=12.5, color=INK2, align="right")
    pw = (1000 - label_w) / 3
    for i, (title, key, fmt) in enumerate(panels):
        vals = [r[key] for r in d]
        hbars(f, label_w + i * pw, 0, pw - 26, labels, vals, colors, fmt, title=title, row_h=row_h,
              vmax=max(vals) * 1.4)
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
    cats = ["gpt-oss-120b\nno glossary", "gpt-oss-120b\n+ glossary", "fine-tuned 4B\n+ glossary"]
    keys = ["big0", "big", "v31"]
    series = [("confidence only", OFF), ("+ the guardrail", ON)]
    val = {(c, s): d["guard"]["auto"][k][i] for c, k in zip(cats, keys) for i, (s, _) in enumerate(series)}
    vbars(f, 0, 0, 600, 300, cats, series, val, pct, vmax=100, title="Safe automation at the 1% wrong limit")
    e = d["guard"]["effect"]
    labels = ["prevented", "false alarms", "missed (other cause)"]
    val2 = {(c, "answers"): e[k] for c, k in zip(labels, ("prevented", "false_alarms", "missed"))}
    vbars(f, 650, 0, 350, 300, labels, [("answers", ON)], val2, lambda v: f"{v:.0f}",
          vmax=max(e.values()) * 1.25 or 1, show_legend=False, title="Agreed answers the guardrail blocked")
    return f


def fig_serving(d: dict) -> Fig:
    f = Fig(1000, 300)
    s31, sb = d["serving"]["v31"]["summary"], d["serving"]["big"]["summary"]
    charts = [("Throughput on one H200 (tokens/s)", "capacity_total_tokens_per_s", lambda v: f"{v:,.0f}"),
              ("p95 per model call at that load (s)", "capacity_e2e_p95_s", lambda v: f"{v:.1f}"),
              ("Own H200: $ per 1M tokens at capacity", "selfhosted_usd_per_m_tokens_at_capacity",
               lambda v: f"${v:.3f}")]
    legend(f, 0, 10, [(NBIG, BIG), (N31, V31)])
    for i, (title, key, fmt) in enumerate(charts):
        vbars(f, i * 344, 30, 312, 270, [""], [(NBIG, BIG), (N31, V31)], {("", NBIG): sb[key], ("", N31): s31[key]},
              fmt, title=title, show_legend=False)
    return f


def fig_levels(d: dict) -> Fig:
    """Throughput and p95 latency at each load level, the 4B (v3.1) and gpt-oss-120b, each alone on the GPU."""
    f = Fig(1000, 330)
    lv = {k: {r["concurrency"]: r for r in d["serving"][k]["levels"]} for k in ("v31", "big")}
    xs = sorted(set(lv["v31"]) | set(lv["big"]))
    legend(f, 0, 10, [(N31, V31), (NBIG, BIG)])
    for i, (title, key, ymax, fmt, limit) in enumerate([
            ("Total tokens/s at each load level", "total_tokens_per_s", 120_000, lambda v: f"{v / 1000:.0f}k", None),
            ("p95 latency per model call (s)", "e2e_p95_s", 14, lambda v: f"{v:.1f}", 8.0)]):
        tick = (lambda v: f"{v:.0f}") if limit else fmt
        x0, y0, w, h = i * 512, 36, 470, 260
        f.text(x0, y0 + 9, title, size=14, weight="bold")
        top, base, left = y0 + 34, y0 + h - 24, x0 + 40
        for t in (0, 0.5, 1):
            yy = base - (base - top) * t
            f.line(left, yy, x0 + w, yy, GRID, 1)
            f.text(left - 6, yy, tick(ymax * t), size=11, color=MUTED, align="right")
        step = (x0 + w - left - 20) / (len(xs) - 1)
        px = {c: left + 10 + j * step for j, c in enumerate(xs)}
        for c in xs:
            f.text(px[c], base + 13, f"{c:,}", size=11, color=INK2, align="center")
        if limit:
            yy = base - (base - top) * limit / ymax
            f.line(left, yy, x0 + w, yy, WRONG, 1.2, dash=True)
            f.text(left + 8, yy - 9, "8 s limit", size=11.5, color=WRONG)
        for k, color, name in (("big", BIG, NBIG), ("v31", V31, N31)):
            pts = [(px[c], base - (base - top) * min(lv[k][c][key], ymax) / ymax, c) for c in xs if c in lv[k]]
            for (xa, ya, _), (xb, yb, _) in zip(pts, pts[1:]):
                f.line(xa, ya, xb, yb, color, 2)
            for xa, ya, c in pts:
                f.dot(xa, ya, color, 46, tip=f"{name} · {c} concurrent: {fmt(lv[k][c][key])}"
                      f"{' tokens/s' if key == 'total_tokens_per_s' else ' s'}")
        f.text(x0 + w / 2, base + 30, "concurrent requests", size=11.5, color=MUTED, align="center")
    cap = d["serving"]["v31"]["summary"]
    f.text(0, 322, f"Capacity, the most tokens/s with p95 within 8 s: {N31} {cap['capacity_total_tokens_per_s']:,.0f} at "
           f"{cap['capacity_concurrency']} concurrent; {NBIG} "
           f"{d['serving']['big']['summary']['capacity_total_tokens_per_s']:,.0f} at "
           f"{d['serving']['big']['summary']['capacity_concurrency']}.", size=12, color=INK2)
    return f


def fig_cost(d: dict) -> Fig:
    f = Fig(1000, 290)
    sb, s31 = d["serving"]["big"]["summary"], d["serving"]["v31"]["summary"]
    cats = ["own H200 at capacity", "W&B Inference price"]
    val = {("own H200 at capacity", NBIG): sb["selfhosted_usd_per_m_tokens_at_capacity"],
           ("own H200 at capacity", N31): s31["selfhosted_usd_per_m_tokens_at_capacity"],
           ("W&B Inference price", NBIG): sb["serverless_usd_per_m_tokens_same_mix"],
           ("W&B Inference price", N31): s31["serverless_usd_per_m_tokens_same_mix"]}
    vbars(f, 0, 0, 1000, 290, cats, [(NBIG, BIG), (N31, V31)], val, lambda v: f"${v:.3f}",
          title="$ per 1M tokens (the 4B's W&B Inference price: Qwen3.6-35B-A3B's rate as a stand-in)")
    return f


def fig_cards(d: dict) -> Fig:
    f = Fig(1000, 170)
    c = d["cards"]
    cards = [(f"¥{c['escalated_1pct']:,.0f}", "per 1% escalated, a month",
              f"{c['q_per_pct']:.0f} questions × {c['minutes']:.0f} min"),
             (f"¥{c['wrong_1pct']:,.0f}", "per 1% wrong, a month", f"{c['q_per_pct']:.0f} × ¥{c['wrong_yen']:,.0f}"),
             (f"${c['ai_usd']:.2f}", f"AI cost of {c['questions']:,} questions", "gpt-oss-120b, 3 samples included")]
    for i, (big, cap, sub) in enumerate(cards):
        x = i * 340
        f.box(x, 0, x + 320, 160, NAVY)
        f.text(x + 160, 56, big, size=36, weight="bold", color=SKY, align="center")
        f.text(x + 160, 102, cap, size=14, weight="bold", color=WHITE, align="center")
        f.text(x + 160, 126, sub, size=12.5, color=PALE, align="center")
    return f


# ---------- GPU memory: measured on the H200, estimated for other GPUs ----------

# GPU, memory as sold (GB), memory type, memory CUDA sees (GiB: the H200's measured, the others about), bandwidth
GPUS = [("H200", 141, "HBM3e", 139.8, "4.8 TB/s"), ("H100", 80, "HBM3", 79.6, "3.35 TB/s"),
        ("A100 80GB", 80, "HBM2e", 79.6, "2.0 TB/s"), ("A100 40GB", 40, "HBM2e", 39.6, "1.6 TB/s"),
        ("L40S", 48, "GDDR6", 45.0, "864 GB/s"), ("L4", 24, "GDDR6", 22.5, "300 GB/s")]
UTIL = 0.90  # vLLM's gpu_memory_utilization for one model alone on a GPU
VLLM_LOGS = {"big_shared": "vllm-large-v3.log", "v31_shared": "vllm-small-v3.log",  # both on the H200 (60% + 25%)
             "big_alone": "vllm-large-rerun.log", "v31_alone": "vllm-v31.log"}  # each alone (90%, 85%)
_MEM = re.compile(r"Free memory on device \([\d.]+/([\d.]+) GiB\) on startup\. Desired GPU memory utilization is "
                  r"\(([\d.]+), ([\d.]+) GiB\)\. Actual usage is ([\d.]+) GiB for consumed memory \(weights \+ "
                  r"non-torch\), ([\d.]+) GiB for peak activation, and ([\d.]+) GiB for CUDAGraph memory")


def vllm_memory(path: Path) -> dict:
    """GPU memory as vLLM reports it at start-up: the GPU, the model's share, the weights, the runtime's own memory
    (other buffers, peak activations, CUDA graphs) and the KV cache it got, in GiB and in tokens."""
    text = path.read_text(errors="replace")
    total, util, budget, consumed, act, graphs = map(float, _MEM.search(text).groups())
    weights = float(re.search(r"Model loading took ([\d.]+) GiB", text).group(1))
    return {"total": total, "util": util, "budget": budget, "weights": weights,
            "runtime": consumed - weights + act + graphs, "fixed": consumed + act, "cudagraph": graphs,
            "kv_gib": float(re.search(r"Available KV cache memory: ([\d.]+) GiB", text).group(1)),
            "kv_tokens": int(re.search(r"GPU KV cache size: ([\d,]+) tokens", text).group(1).replace(",", ""))}


def gpu_estimate(m: dict, model: str, gib: float, util: float = UTIL) -> dict | None:
    """The KV cache a model gets alone on a GPU with gib of memory, sized the way vLLM sizes it: its share of the GPU
    minus the weights and peak activations measured on the H200 (CUDA graphs come on top). This reproduces the H200's
    measured KV caches exactly. None if it doesn't fit."""
    a = m[f"{model}_alone"]
    kv = util * gib - a["fixed"]
    if kv <= 0:
        return None
    return {"kv_gib": kv, "tokens": kv * a["kv_tokens"] / a["kv_gib"]}


def both_left(m: dict, gib: float) -> float:
    """GiB left for both KV caches if both models shared a GPU of gib, everything else counted, at 100%."""
    return gib - sum(m[f"{k}_alone"]["fixed"] + m[f"{k}_alone"]["cudagraph"] for k in ("big", "v31"))


def shared_free(m: dict) -> float:
    return m["big_shared"]["total"] - sum(m[k]["weights"] + m[k]["runtime"] + m[k]["kv_gib"]
                                          for k in ("big_shared", "v31_shared"))


def tokens_label(t: float) -> str:
    return f"{t / 1e6:.2f}M" if t >= 1e6 else f"{t / 1e3:,.0f}k"


def fig_memory(d: dict) -> Fig:
    """GPU memory on the H200 as vLLM reported it: weights, runtime, KV cache, free."""
    m = d["memory"]
    f = Fig(1000, 236)
    total, x0 = m["big_alone"]["total"], 250
    sc = (1000 - x0) / total
    legend(f, 0, 10, [("gpt-oss-120b weights", BIG), ("gpt-oss-120b KV cache", KV_BIG), ("4B weights", V31),
                      ("4B KV cache", OFF), ("runtime (activations, CUDA graphs)", MUTED), ("free", GRID)], size=11.5)
    rows = [("Both models (the live demo)", ("big_shared", "v31_shared"),
             f"60% + 25% of {total:.1f} GiB; the KV caches hold {m['big_shared']['kv_tokens']:,} and "
             f"{m['v31_shared']['kv_tokens']:,} tokens"),
            ("gpt-oss-120b alone (benchmark)", ("big_alone",),
             f"90%; the KV cache holds {m['big_alone']['kv_tokens']:,} tokens "
             f"({m['big_alone']['kv_tokens'] // 32768} full 32k-token contexts)"),
            ("fine-tuned 4B alone (evaluations)", ("v31_alone",),
             f"85%; the KV cache holds {m['v31_alone']['kv_tokens']:,} tokens "
             f"({m['v31_alone']['kv_tokens'] // 32768} full 32k-token contexts)")]
    for i, (name, keys, caption) in enumerate(rows):
        y = 36 + i * 66
        f.text(x0 - 14, y + 18, name, size=12.5, align="right", weight="bold" if i == 0 else "normal")
        x = x0
        for k in keys:
            mm, big = m[k], k.startswith("big")
            who = NBIG if big else N31
            for label, gib, color, ink in (("weights", mm["weights"], BIG if big else V31, WHITE),
                                           ("", mm["runtime"], MUTED, WHITE),
                                           ("KV cache", mm["kv_gib"], KV_BIG if big else OFF, INK)):
                w = gib * sc
                f.seg(x, y + 4, x + max(w - 2, 1), y + 32, color, tip=f"{who} · {label or 'runtime'}: {gib:.1f} GiB")
                txt = f"{label} {gib:.1f}" if label and w > 96 else (f"{gib:.1f}" if label and w > 30 else "")
                if txt:
                    f.text(x + 6, y + 18, txt, size=11.5, color=ink, weight="bold")
                x += w
        free = total - (x - x0) / sc
        f.seg(x, y + 4, 1000, y + 32, GRID, tip=f"free: {free:.1f} GiB")
        if 1000 - x > 62:
            f.text(x + 6, y + 18, f"free {free:.1f}", size=11.5, color=INK2)
        f.text(x0, y + 45, caption, size=11, color=MUTED)
    return f


def fig_gpus(d: dict) -> Fig:
    """Each model alone, or both, on other GPUs: the KV cache vLLM would give it (estimated from the H200)."""
    m = d["memory"]
    rh = 46
    f = Fig(1000, 34 + rh * len(GPUS) + 6)
    f.seg(0, 0, 1000, 34, NAVY)
    for x, t in ((0, "GPU · memory · bandwidth"), (260, "gpt-oss-120b alone, 90%"), (520, "fine-tuned 4B alone, 90%"),
                 (780, "both on one GPU")):
        f.text(x + 14, 17, t, size=12.5, weight="bold", color=WHITE)
    kv_max = max(e["kv_gib"] for g in GPUS for k in ("big", "v31") if (e := gpu_estimate(m, k, g[3])))
    for i, (name, sold, kind, gib, bw) in enumerate(GPUS):
        y = 34 + i * rh
        f.seg(0, y, 1000, y + rh, PANEL if i % 2 == 0 else WHITE)
        f.text(14, y + 16, name + ("  · what we ran" if name == "H200" else ""), size=13.5, weight="bold")
        f.text(14, y + 33, f"{sold} GB {kind} · {bw}", size=11.5, color=INK2)
        for x, k, color in ((260, "big", BIG), (520, "v31", V31)):
            e = gpu_estimate(m, k, gib)
            if e is None:
                f.text(x + 14, y + rh / 2, f"doesn't fit: {m[k + '_alone']['weights']:.0f} GiB of weights",
                       size=12, color=WRONG)
                continue
            f.text(x + 14, y + 15, f"KV cache {e['kv_gib']:.1f} GiB · {tokens_label(e['tokens'])} tokens", size=12)
            f.seg(x + 14, y + 27, x + 14 + 220 * e["kv_gib"] / kv_max, y + 34, color,
                  tip=f"{name} · {NBIG if k == 'big' else N31}: KV cache {e['kv_gib']:.1f} GiB")
        if name == "H200":
            text, ink = f"yes: {shared_free(m):.1f} GiB left free", INK
        elif gpu_estimate(m, "big", gib) is None:
            text, ink = "no", INK2
        else:
            text, ink = f"no: {both_left(m, gib):.1f} GiB for both KV caches", INK2
        f.text(794, y + rh / 2, text, size=12, color=ink, weight="bold" if name == "H200" else "normal")
    f.line(0, 34 + rh * len(GPUS), 1000, 34 + rh * len(GPUS), EDGE, 1)
    return f


# ---------- the numbers ----------

def numbers(results: Path = RESULTS) -> dict:
    """Every number the charts show, from the logged results."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from ja_sql.business import guard_effect, load_assumptions, summarize
    from ja_sql.stats import mcnemar_exact

    a = load_assumptions(ROOT / "business_assumptions.json")
    s31, big, base, big0 = ("vllm-qwen3-4b-sft-v3-1-glossary-n3", "vllm-gpt-oss-120b-glossary-n3",
                            "vllm-qwen3-4b-glossary-n3", "vllm-gpt-oss-120b-n3")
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
                    ("fine-tuned 4B (v3.1) + glossary", s31), ("4B, not fine-tuned, + glossary", base)):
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
    d["serving"] = {k: json.loads((results / f"serving_{p}.json").read_text())
                    for k, p in (("v31", "vllm-qwen3-4b-sft-v3-1"), ("big", "vllm-gpt-oss-120b"))}
    d["bakeoff"] = {k: {"values_kept": 100 * v["values_kept"], "comet": v["comet"], "chrf": v["chrf"]}
                    for k, v in json.loads((results / "translate" / "bakeoff.json").read_text())["systems"].items()}
    q, minutes, wrong_yen = a["questions_per_month"], a["analyst_minutes_per_question"], a["cost_per_wrong_answer_yen"]
    per_pct = q / 100
    d["cards"] = {"questions": q, "minutes": minutes, "q_per_pct": per_pct, "wrong_yen": wrong_yen,
                  "escalated_1pct": per_pct * minutes / 60 * a["analyst_yen_per_hour"],
                  "wrong_1pct": per_pct * wrong_yen,
                  "ai_usd": d["serving"]["big"]["summary"]["usd_per_question"] * q}
    d["memory"] = {k: vllm_memory(results / "logs" / f) for k, f in VLLM_LOGS.items()}
    tr = results / "training_runs.json"
    d["training_runs"] = json.loads(tr.read_text()) if tr.exists() else None
    return d


def training_runs(api, entity: str, project: str) -> list[dict]:
    """Per training configuration, the mean over its runs of: best validation loss, median tokens/s per GPU and
    median MFU. The run summary's perf/tokens_per_s_per_gpu is the last step's value, so the median is taken from
    the history, the same way train_sft_local.py takes perf/mfu_median."""
    labels = {("sft-gold", 8, False): "v1 · rank 8", ("sft-gold", 32, False): "v1 · rank 32",
              ("sft-gold", 8, True): "v1 · rank 8, no checkpointing", ("sft-gold-v2", 8, True): "v2",
              ("sft-mix-v3", 8, True): "v3 · real public data", ("sft-mix-v3.1", 8, True): "v3.1 · + 42 targeted"}
    groups: dict[str, list] = {}
    for r in api.runs(f"{entity}/{project}", filters={"display_name": {"$regex": "^local-"}, "state": "finished"}):
        if set(r.tags or []) & {"sandbox-superseded", "smoke"}:
            continue
        key = (str(r.config.get("data", "")).split(":")[0], int(r.config.get("lora_r", 0)),
               bool(r.config.get("no_grad_ckpt", False)))
        if key in labels and all(r.summary.get(m) is not None for m in ("eval/best_loss", "perf/mfu_median")):
            tps = sorted(h["perf/tokens_per_s_per_gpu"] for h in r.scan_history(keys=["perf/tokens_per_s_per_gpu"])
                         if h.get("perf/tokens_per_s_per_gpu") is not None)
            groups.setdefault(labels[key], []).append(
                {"best_loss": r.summary["eval/best_loss"], "mfu": r.summary["perf/mfu_median"],
                 "tokens_s": tps[len(tps) // 2], "max_mem_gib": r.summary.get("perf/max_mem_gib") or 0.0,
                 "gpu_mem_gib": r.summary.get("nebius/mem_used_gib_max") or 0.0})  # PyTorch peak; GPU total
    return [{"label": label, "runs": len(ss), **{m: sum(s[m] for s in ss) / len(ss)
                                                 for m in ("best_loss", "tokens_s", "mfu", "max_mem_gib",
                                                           "gpu_mem_gib")}}
            for label, ss in ((lab, groups.get(lab)) for lab in labels.values()) if ss]


# ---------- registry, spec, preview ----------

# figure key -> (builder, takes the numbers?)
FIGURES = {"fig_inference": (fig_inference, False), "fig_training": (fig_training, False),
           "fig_agreement": (fig_agreement, False), "fig_guardrail": (fig_guardrail, False),
           "fig_records": (fig_records, False), "fig_bakeoff": (fig_bakeoff, True),
           "fig_training_runs": (lambda d: fig_training_runs(d["training_runs"]), True),
           "fig_benchmark": (fig_benchmark, True), "fig_factory_runs": (fig_factory_runs, True),
           "fig_unseen": (fig_unseen, True), "fig_safe_runs": (fig_safe_runs, True),
           "fig_glossary": (fig_glossary, True), "fig_guard_effect": (fig_guard_effect, True),
           "fig_serving": (fig_serving, True), "fig_levels": (fig_levels, True), "fig_cost": (fig_cost, True),
           "fig_cards": (fig_cards, True), "fig_loop": (fig_loop, False), "fig_memory": (fig_memory, True),
           "fig_gpus": (fig_gpus, True)}
# the figures' sizes, so the report can size its panels without the data
SIZES = {"fig_inference": (1000, 560), "fig_training": (1000, 590), "fig_agreement": (1000, 150),
         "fig_guardrail": (1000, 372), "fig_records": (1000, 380), "fig_bakeoff": (1000, 170),
         "fig_training_runs": (1000, 268), "fig_benchmark": (1000, 268), "fig_factory_runs": (1000, 300),
         "fig_unseen": (1000, 320), "fig_safe_runs": (1000, 290), "fig_glossary": (1000, 320),
         "fig_guard_effect": (1000, 300), "fig_serving": (1000, 300), "fig_levels": (1000, 330),
         "fig_cost": (1000, 290), "fig_cards": (1000, 170), "fig_loop": (1000, 296), "fig_memory": (1000, 236),
         "fig_gpus": (1000, 316)}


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
        return {"field": fld(n) if n != "font_px" else n, "type": t, "scale": scale, "legend": {"disable": True}}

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
    # text keeps its place in the layout at any panel size: its size scales like the shapes around it
    scaled = {"calculate": f"datum['{fld('size')}'] * min(width / datum['{fld('fw')}'], "
                           f"height / datum['{fld('fh')}'])", "as": "font_px"}
    for align in ("left", "center", "right"):
        for weight in ("normal", "bold"):
            test = f"{kind('text')} && datum['{fld('align')}'] === '{align}' && datum['{fld('weight')}'] === '{weight}'"
            t = layer(test, {"type": "text", "align": align, "baseline": "middle", "fontWeight": weight},
                      {"text": {"field": fld("text"), "type": "nominal"},
                       "size": raw("font_px", "quantitative"), "color": raw("fill")})
            t["transform"].append(scaled)
            layers.append(t)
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
        # Arial: the browser falls through FONT to a sans font; Arial is a little wider than the report's, so text
        # that fits here fits there
        p.write_bytes(vlc.vegalite_to_png(spec(fig["rows"], fig["w"], fig["h"], font="Arial"), scale=scale))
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
