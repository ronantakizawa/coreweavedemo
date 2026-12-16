"""Offline checks for the W&B Report and the evidence behind it. No API key or network needed.

Run: python tests/test_report.py

build_deck_report.py builds the W&B Report, its figures drawn by W&B custom charts from report_figures.py. These tests
pin the report's structure (parts, sections, panels), that its numbers match the logged results, that nothing
self-hosted shows, and the figures' drawing rules; also the test set read from a result file's name
(rescore_lenient.py), the training-data alias rewrite (make_sft_v2.realias) and the statistics of the flagged BIRD
questions. A few tests need results/ (make results) or the macOS Arial fonts, and skip without them.
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import build_deck_report as D  # noqa: E402

# The W&B Report shows the W&B Inference runs only: no GPU vendor and no self-hosted serving
SELF_HOSTED = ("nebius", "h200", "vllm", "external gpu vendor", "the vm")
# The report gives p values without naming the statistical methods behind them (the user's call)
METHOD_NAMES = ("mcnemar", "wilson", "bootstrap")


def split_jargon(text: str) -> list[str]:
    """Each standalone "dev" in a text, with some context: the benchmarks' tests go by their names (Spider, BIRD), never
    by their split's (the user's call). Names in code (spider_dev_ja) and file paths don't count."""
    return re.findall(r".{0,30}\bdev\b.{0,10}", text, re.I)


def self_hosted_words(text: str) -> list[str]:
    """The SELF_HOSTED words a text contains, in any case."""
    return [w for w in SELF_HOSTED if w in text.lower()]


def test_realias_keeps_meaning():
    """make_sft_v2.realias (training data v2: varied table aliases) renames aliases without changing the query."""
    import random
    import make_sft_v2 as V
    sql = 'SELECT SUM(f."返品数") FROM "出荷実績" f JOIN "倉庫" s ON f."倉庫ID" = s."倉庫ID" WHERE s."倉庫名" = \'広島倉庫\''
    # a new alias equal to an old one (f -> s while s still names 倉庫) must not rename both
    class Pick(random.Random):
        """Always draws the letters s and u: f becomes s while s still names 倉庫."""
        def sample(self, pop, k):
            return ["s", "u"][:k]
    out = V.realias(sql, "letters", Pick())
    assert out == 'SELECT SUM(s."返品数") FROM "出荷実績" s JOIN "倉庫" u ON s."倉庫ID" = u."倉庫ID" WHERE u."倉庫名" = \'広島倉庫\'', out
    # the other two styles: no aliases (columns qualified by table name), and numbered (t1, t2)
    assert V.realias(sql, "none", random.Random(0)) == ('SELECT SUM("出荷実績"."返品数") FROM "出荷実績" JOIN "倉庫" ON '
                                                       '"出荷実績"."倉庫ID" = "倉庫"."倉庫ID" WHERE "倉庫"."倉庫名" = \'広島倉庫\'')
    assert V.realias(sql, "numbered", random.Random(0)).startswith('SELECT SUM(t1."返品数") FROM "出荷実績" t1 JOIN "倉庫" t2')


def test_deck_report_follows_the_deck():
    # the W&B Report tells the deck's story from the agenda to "Thank you!", one section per slide, then an appendix;
    # every figure is a W&B custom chart over the figures run, and the training run's curves are native W&B charts over
    # that run itself; no screenshots, no markdown tables, nothing self-hosted (SELF_HOSTED)
    import wandb_workspaces.reports.v2 as wr
    import report_figures as F
    blocks = D.blocks("abc123", "ent/report-figure-x")  # built offline: a made-up figures run ID and chart preset
    # the blocks with those of the collapsed sections (five in the appendix, kept collapsed as laid out in W&B's editor)
    flat = [x for b in blocks for x in [b, *(getattr(b, "collapsed_blocks", None) or [])]]
    # the code's link first, then the agenda (the user's layout in W&B's editor); no cover block
    assert isinstance(blocks[0], wr.P) and "github.com/ronantakizawa/coreweavedemo" in str(blocks[0].text)
    assert isinstance(blocks[1], wr.H2) and blocks[1].text == "Agenda"
    parts = [b.text for b in blocks if isinstance(b, wr.H1)]
    assert parts == ["Project overview", "Part 1: The agent and the fine-tuned model", "Part 2: Evaluations and results",
                     "Part 3: Business and cost", "Design decisions", "Part 4: Benefits of CoreWeave Forge",
                     "Final Remarks", "Thank you!", "Appendix"], parts
    slides = [b.text for b in blocks if isinstance(b, wr.H2)]
    assert len(slides) == 36, slides
    # under the closing part's title, the project in three sentences
    close = blocks[next(i for i, b in enumerate(blocks) if isinstance(b, wr.H1) and b.text == "Final Remarks") + 1]
    assert isinstance(close, wr.P) and close.text.startswith("This report builds") and close.text.count(". ") == 2
    # the appendix in the report's own order: the agent (its three tools, the factory database's tables, one question's
    # trace in Weave), the fine-tune (where the data comes from, what the training run records, how fine-tuning learns
    # on one example, how the loss changes the model), the evaluations (how an answer is scored), the cost analysis,
    # then the libraries; five are collapsed (the only collapsed sections in the English report)
    assert slides[-10:] == ["The agent's three tools", "The factory database's tables",
                            "Tracing in Weave: one question, end to end",
                           "Where the training and test data come from", "What the training run records",
                           "How fine-tuning learns: one example, token by token", "How the loss changes the model",
                           "How an answer is scored against the gold SQL", "Cost analysis: all the money is analyst time",
                           "Libraries behind this report"], slides[-10:]
    collapsed = [b.text for b in blocks if isinstance(b, wr.H2) and b.collapsed_blocks]
    assert collapsed == ["Tracing in Weave: one question, end to end", "What the training run records",
                         "How fine-tuning learns: one example, token by token", "How the loss changes the model",
                         "Cost analysis: all the money is analyst time"], collapsed
    # the agenda lists the appendix in the same order
    agenda = next(b.text for b in blocks[1].collapsed_blocks or blocks[2:4] if isinstance(b, wr.MarkdownBlock))
    assert agenda.splitlines()[-1].startswith("8. **Appendix:** the agent's three tools, the factory database's "
                                              "tables, tracing in Weave, where the training and test data come from, "
                                              "what the training run records")
    # sections cut in W&B's editor stay cut
    assert not {"How the training data was built", "Open vs closed: Claude Haiku 5.5 trails both open models on this "
                "harness", "What keeps a customer on CoreWeave: what accumulates over time",
                "What Forge took off my hands"} & set(slides)
    # the overview is the project in detail, one bold label over its bullets (the user's text from W&B's editor, after
    # an empty paragraph of theirs); the next section defines the three numbers
    at = [i for i, b in enumerate(blocks) if isinstance(b, wr.H2) and b.text == "A Japanese analytics assistant, built with W&B"]
    assert isinstance(blocks[at[0] + 1], wr.P) and not blocks[at[0] + 1].text
    overview = blocks[at[0] + 2]
    groups = overview.text.split("\n\n")
    assert groups[0] == "**The project in detail:**" and len(groups) == 2, groups
    assert [line.split(":**")[0] for line in groups[1].splitlines()] == [
        f"- **{x}" for x in ("Build", "Train", "Evaluate", "Guard", "Result", "Glossary and guardrail")]
    # Claude Haiku 5.5 is named wherever gpt-oss-120b's results are: among the models evaluated, and in the result
    assert all("Claude Haiku 5.5" in line for line in groups[1].splitlines()
               if line.startswith(("- **Evaluate", "- **Result")))
    # what the factory database holds comes between the overview and why: a W&B table, then two bullets
    assert slides.index("A Japanese analytics assistant, built with W&B") + 1 == slides.index("The data: a manufacturer's database")
    assert slides.index("The data: a manufacturer's database") + 1 == slides.index("Why this project, and how it's measured")
    # the signals on live traffic follow the harness sections and end Part 2
    signals = "Signals on live traffic: what's scored, and when someone looks"
    assert slides.index("What the guardrail did") + 1 == slides.index(signals)
    assert slides.index(signals) + 1 == slides.index("AI cost: per token, at list prices")
    # the design decisions, the bets alone, follow the GPU slide and come before the benefits of Forge
    assert (slides[slides.index("Running it on your own GPUs: CoreWeave or on-prem") + 1:
                   slides.index("CoreWeave tools we used, and where")]
            == ["The bets: what we decided, and what each one bought"])
    # running the two models on their own GPUs follows the case for the fine-tuned 27B
    assert (slides.index("Why the fine-tuned 27B has potential for customers with limited compute") + 1
            == slides.index("Running it on your own GPUs: CoreWeave or on-prem"))
    # the added sections open their parts (the database before its results, the tools before the benefits)
    assert slides.index("The factory database behind the test") + 1 == slides.index("Benchmark: every configuration on the factory test")
    # comparing evaluations in Weave follows the unseen databases, the last of the two models' results
    unseen = ("Unseen real databases: the fine-tuned 27B beats gpt-oss-120b on Spider, level on the other two; "
              "Claude Haiku 5.5 trails both")
    assert slides.index(unseen) + 1 == slides.index("Comparing evaluations in Weave: only on the same test")
    assert (slides.index("CoreWeave tools we used, and where") + 1
            == slides.index("How this project captured the benefits of CoreWeave Forge"))
    assert slides.index("How this project captured the benefits of CoreWeave Forge") + 1 == slides.index("What we'd do next")
    assert not any(s.startswith("Inference architecture") for s in slides)  # taken out for now
    assert "What changed from the plan, and why" not in slides and "Product feedback" not in slides
    glossary, guardrail = "The glossary: what 年度 means, in six lines", "年度 guardrail: agreeing on the wrong period escalates"
    assert slides.index(glossary) < slides.index(guardrail)  # the terms are explained before the guardrail uses them
    # the training run follows the harness (one question's trace moved to the appendix)
    assert slides.index(guardrail) + 1 == slides.index("In W&B: the training run")
    # the artifact block opens on Overview whatever tab it's given: the lineages are links to the lineage pages
    assert not any(isinstance(b, wr.WeaveBlockArtifact) for b in blocks)
    assert D.LINEAGE.endswith("/lineage") and D.LORA_LINEAGE.endswith("/lineage")
    assert no_version_story("\n".join(str(b.text) for b in flat if hasattr(b, "text")))
    grids = [g for g in flat if isinstance(g, wr.PanelGrid)]
    assert not any(isinstance(p, wr.MediaBrowser) for g in grids for p in g.panels)
    charts = [g for g in grids if isinstance(g.panels[0], wr.CustomChart)]
    # no W&B table panels (they showed "No rows to display", and the user asked for none): what the factory database
    # holds and the scoring rules are tables drawn as figures, the first on the data slide, the second where the scoring
    # rules are explained; the tables stay logged to the figures run (the signals on live traffic: logged, not shown)
    assert not any(isinstance(x, wr.WeavePanelSummaryTable) for g in grids for x in g.panels)
    drawn = [g.panels[0].query["summaryTable"]["tableKey"] for g in charts]
    assert [k for k in drawn if k in D.TABLE_FIGURES] == list(D.TABLE_FIGURES)
    data = next(i for i, b in enumerate(blocks) if isinstance(b, wr.H2) and b.text == "The data: a manufacturer's database")
    assert blocks[data + 1] in charts and blocks[data + 1].panels[0].query["summaryTable"]["tableKey"] == "fig_factory_data"
    assert set(D.report_tables([])) == {D.FACTORY_TABLE, D.SIGNALS_TABLE, D.SCORING_TABLE}
    assert all(len(r) == len(D.FACTORY_COLUMNS) for r in D.FACTORY_ROWS) and len(D.FACTORY_ROWS) == 5
    # the training charts' guide follows their note: each chart's average, in the grid's order
    note = next(i for i, b in enumerate(blocks) if isinstance(b, wr.MarkdownBlock)
                and b.text.startswith("*The charts are the run's own logged data"))
    guide = blocks[note + 1].text
    assert guide.startswith("**Reading the charts**") and guide.count("\n- **") == 7 and guide.count(", average ") == 7
    # the training row, when the dataset Artifact is downloaded: a conversation in bullets, not a table or raw JSON
    if F.training_example() is not None:
        convo = next(b.text for b in flat if isinstance(b, wr.MarkdownBlock) and b.text.startswith("- **Tools:**"))
        assert "2025年度の日用品の返品数は合計でいくつ？ (how many household goods" in convo
        assert "ERROR: OperationalError" in convo and "the result is 2,448" in convo and '"parameters"' not in convo
        assert "```" not in convo and all(len(t) <= D.CUT + 4 for t in re.findall(r"Tool result:\*\* `([^`]*)`", convo))
    # the one native chart grid: the training run's own curves, over the training run
    native = [g for g in grids if g not in charts]
    assert len(native) == 1 and all(isinstance(x, wr.LinePlot) for x in native[0].panels), native
    assert native[0].runsets[0].filters == f"ID == '{F.TRAINING_RUN}'" and len(native[0].panels) == 7
    # the last row: GPU utilization and tensor cores active, side by side, each the training worker's series by time
    gpu, tensor = native[0].panels[-2:]
    assert [gpu.title, tensor.title] == ["GPU utilization (%)", "Tensor cores active (%)"]
    assert gpu.metric_regex == r"^system[./]gpu\.0\.gpu/" and tensor.metric_regex == r"^system[./]gpu\.0\.pipeTensorActive/"
    assert [(x.layout.x, x.layout.y, x.layout.w) for x in (gpu, tensor)] == [(0, 12, 12), (12, 12, 12)]
    assert sorted(drawn) == sorted([*F.SIZES, *D.TABLE_FIGURES])
    assert all(g.panels[0].chart_name == "ent/report-figure-x" and g.hide_run_sets
               and g.runsets[0].filters == "Metric('ID') == 'abc123'" for g in charts)
    assert all(3 <= g.panels[0].layout.h <= 14 for g in charts)  # each figure fits on one screen
    text = "\n".join(str(b.text) for b in flat if hasattr(b, "text"))
    assert "|---" not in text and not self_hosted_words(text), self_hosted_words(text)
    # no "harness" (the user: name the glossary, the vote and the guardrail); why gpt-oss-120b costs less (a mixture
    # of experts); Spider and BIRD explained where the report first names them, and the three unseen tests described
    assert "harness" not in text.lower(), "harness"
    assert "mixture-of-experts (MoE) model. Most of its 117B parameters" in text
    assert text.index("Spider") == text.index("Spider and BIRD (two public benchmarks for turning questions into SQL")
    assert text.index("Spider and BIRD (two public") < text.index("- **The three tests:** Spider (981 questions")
    assert not [w for w in METHOD_NAMES if w in text.lower()]  # p values, without naming the method
    assert not split_jargon(text) and not split_jargon(json.dumps(D.SCORING_RULES)), split_jargon(text)
    # the message: the fine-tuned 27B has potential for customers with limited compute, not "deploy gpt-oss-120b"
    assert not [s for s in ("Deploy now", "deployed", "today's deployment", "deploy decision's") if s in text]
    assert "The fine-tuned 27B has potential for customers with limited compute" in text and "L40" in text
    # the three numbers each result is given in: accuracy, safe automation and groundedness, each in plain words
    three = next(b.text for b in flat if isinstance(b, wr.MarkdownBlock)
                 and b.text.startswith("**Three numbers, measured on every question:**"))
    assert [line.split(":**")[0] for line in three.split("\n\n")[1].splitlines()] == [
        f"- **{x}" for x in ("Accuracy", "Safe automation", "Grounded", "Example")]
    # Claude Haiku 5.5 is shown wherever gpt-oss-120b is compared: every Part 2 and Part 3 section naming gpt-oss-120b
    # names Claude Haiku 5.5 too, but the signals on live traffic (only gpt-oss-120b served that traffic)
    assert not [t for t, body in sections(blocks, "Part 2: Evaluations and results", "Design decisions")
                if "gpt-oss-120b" in body and "Claude Haiku 5.5" not in body and t != signals]
    md = "\n".join(b.text for b in flat if isinstance(b, wr.MarkdownBlock))
    # no inline math, no strikethrough: every $ and ~ escaped (md())
    assert "\\$0.00082" in md and "$" not in md.replace("\\$", "") and "~" not in md.replace("\\~", "")



def sections(blocks: list, first: str, end: str) -> list[tuple[str, str]]:
    """Each section (H2) from the part titled `first` up to the part titled `end`: its title, and its text with its
    figures' keys and its tables' names (a chart is named by the figure it shows)."""
    import wandb_workspaces.reports.v2 as wr
    out, on = [], False
    for b in blocks:
        if isinstance(b, wr.H1):
            on = (on or b.text == first) and b.text != end
        elif on and isinstance(b, wr.H2):
            out.append((b.text, ""))
        elif on and out:
            if isinstance(b, wr.PanelGrid):
                q = getattr(b.panels[0], "query", None) or {}
                part = q.get("summaryTable", {}).get("tableKey", "") or getattr(b.panels[0], "table_name", "")
            else:
                part = str(getattr(b, "text", ""))
            out[-1] = (out[-1][0], out[-1][1] + "\n" + part)
    return out


def test_publish_stops_on_live_edits():
    # the report can be edited in W&B's editor, and publishing replaces every block: it stops when the live report
    # matches neither what was last published from here nor the new blocks, and goes through when it matches either
    import types
    import wandb_workspaces.reports.v2 as wr
    last, new = [wr.H2("A"), wr.P("old")], [wr.H2("A"), wr.P("new")]
    edited = [wr.H2("A", collapsed_blocks=[wr.P(["see ", wr.Link("this", "https://x")])])]  # collapsed in the editor
    assert D.outline(edited) == ["H2: A", "    P: see [this](https://x)"]
    keep = D.SNAPSHOT
    with tempfile.TemporaryDirectory() as tmp:
        D.SNAPSHOT = Path(tmp) / "outline.json"
        try:
            D.SNAPSHOT.write_text(json.dumps(D.outline(last)))
            for live in (last, new):  # unchanged since the last publish, or already the new blocks
                D.stop_if_edited(types.SimpleNamespace(blocks=live), new)
            try:
                D.stop_if_edited(types.SimpleNamespace(blocks=edited), new)
                raise AssertionError("an edited live report didn't stop the publish")
            except SystemExit as e:
                assert "-P: old" in str(e) and "+    P: see [this](https://x)" in str(e), e
        finally:
            D.SNAPSHOT = keep


def test_figures():
    # the diagrams draw at their registered sizes, inside their frames, and show nothing self-hosted
    import report_figures as F
    for key, (build, needs) in F.FIGURES.items():
        if needs:  # the charts need the logged numbers: test_deck_numbers draws them
            continue
        fig = build()
        assert (fig.w, fig.h) == F.SIZES[key], key
        assert all(0 <= r["x"] <= fig.w and 0 <= r["y"] <= fig.h for r in fig.rows), key
        assert not any(self_hosted_words(r["text"]) or split_jargon(r["text"]) for r in fig.rows), key
        assert all(len(row) == len(F.COLUMNS) for row in fig.table())
        assert {r["fill"] for r in fig.rows} | {r["stroke"] for r in fig.rows} <= set(F.PALETTE), key
        assert {r["shape"] for r in fig.rows} - {""} <= set(F.SHAPES), key
    s = F.spec()
    assert s["data"] == {"name": "wandb"} and "${field:kind}" in str(s)  # W&B fills the fields from the table
    assert "null" not in json.dumps(s)  # the report renderer drops nulls: axes would reappear, colors remap
    # text size through a plain scale: a size computed from the view's width/height is empty in the report's renderer,
    # which then draws every label in the canvas default (10 px, never bold)
    assert "width /" not in json.dumps(s) and "height /" not in json.dumps(s)
    texts = [layer for layer in s["layer"] if layer["mark"]["type"] == "text"]
    assert len(texts) == 6 and all(t["encoding"]["size"]["scale"]["range"] == [0, 1000 * F.TEXT_SCALE] for t in texts)
    assert s["config"]["font"] == F.FONT  # a font that isn't a string fails every label's measurement
    # every family is quoted or a run of CSS identifiers: one bad name ("Source Sans 3" unquoted, 3 isn't an
    # identifier) makes the browser reject the whole font, size and weight too, and draw all text at 10 px, never bold
    ident = r"-?[A-Za-z_][A-Za-z0-9_-]*"
    assert all(re.fullmatch(rf'"[^"]+"|{ident}( {ident})*', f.strip()) for f in F.FONT.split(",")), F.FONT


def test_table_figures():
    # the report's tables drawn as figures: every cell's text kept, in order (wrapping only breaks lines at spaces or
    # between Japanese characters), the header row dark, the report's palette, nothing self-hosted
    import report_figures as F
    figs = D.table_figures()
    assert tuple(figs) == D.TABLE_FIGURES
    for (key, fig), (columns, rows) in zip(figs.items(), [(D.FACTORY_COLUMNS, D.FACTORY_ROWS),
                                                          (D.SCORING_COLUMNS, D.SCORING_RULES)]):
        texts = [r["text"] for r in fig.rows if r["kind"] == "text"]
        squash = lambda xs: "".join("".join(x.split()) for x in xs)  # noqa: E731
        assert squash(texts) == squash(c for r in [columns, *rows] for c in r), key
        assert {r["fill"] for r in fig.rows} <= set(F.PALETTE) and F.NAVY in {r["fill"] for r in fig.rows}, key
        assert all(0 <= r["x"] <= fig.w and 0 <= r["y"] <= fig.h for r in fig.rows), key
        assert not any(self_hosted_words(t) for t in texts), key
    # wrap(): no line wider than asked, Japanese names whole in English text, no line starting with a closing mark
    stops = D.FACTORY_ROWS[4][1]  # English with Japanese names: the names stay whole, on a line of their own here
    assert F.wrap(stops, 400, 14.5) == [stops.split(" (")[0], "(" + stops.split(" (")[1]], F.wrap(stops, 400, 14.5)
    lines = F.wrap("設備の停止ごとの日付、停止時間（分）、原因（設備故障、材料不足、品質異常、段取り替え）", 300, 14.5)
    assert all(F.tw(x, 14.5) <= 300 for x in lines) and not any(x[0] in F.NO_START for x in lines), lines


def test_schema_figure():
    # the appendix's diagram of the factory database is the database itself: every table with its row count, every
    # column with its type, PK on the primary keys and FK → the table on the foreign keys, an arrow for each foreign key
    # labeled with its column, everything inside the canvas and in the palette; a description for every table and
    # column, and none for one the database lacks (fig_schema() asserts it)
    import report_figures as F
    s, fig = F.schema(), F.fig_schema()
    texts = [r["text"] for r in fig.rows if r["kind"] == "text"]
    assert list(s) == ["工場", "製品", "生産実績", "設備", "停止記録"], list(s)
    for t, info in s.items():
        assert t in texts and f"{info['rows']:,} rows" in texts and F.SCHEMA_GLOSS[t] in texts, t
        for c, kind, pk in info["columns"]:
            assert c in texts and kind in texts and F.SCHEMA_MEANING[t][c] in texts, (t, c)
            assert ("PK" in texts) if pk else True
        assert all(f"FK → {ref}" in texts and c in texts for c, ref in info["refs"].items()), t
    refs = [(t, c, ref) for t, info in s.items() for c, ref in info["refs"].items()]
    assert len(refs) == 4 and sum(r["kind"] == "head" for r in fig.rows) == 4, refs
    keys = [r["text"] for r in fig.rows if r["kind"] == "text" and r["weight"] == "bold" and r["text"][:2] in ("PK", "FK")]
    assert sorted(keys) == sorted(["PK"] * len(s) + [f"FK → {ref}" for _, _, ref in refs]), keys
    assert all(0 <= r["x"] <= fig.w and 0 <= r["y"] <= fig.h for r in fig.rows)
    assert {r["fill"] for r in fig.rows} | {r["stroke"] for r in fig.rows} <= set(F.PALETTE)


def test_deck_numbers():
    # the report's numbers (its text and charts) match the logged results; needs results/ (make results)
    if not (D.RESULTS / f"{D.S31}_t0.jsonl").exists():
        print("skip test_deck_numbers: no results/ (make results)")
        return
    D.check()  # exits if a number written in the report's text differs from the results
    # the signals table: one line a signal or judge-free measure, a cell for every column, nothing self-hosted
    signals = D.signals_table()
    assert len(signals) == 5 and all(len(r) == len(D.SIGNALS_COLUMNS) for r in signals), signals
    assert not self_hosted_words(" ".join(map(str, sum(signals, []))))
    import report_figures as F
    figs = F.draw_all(F.numbers())
    assert sorted(figs) == sorted(F.SIZES)
    assert not any(self_hosted_words(r["text"]) or any(w in r["text"].lower() for w in METHOD_NAMES)
                   for f in figs.values() for r in f.rows)
    # nor do the W&B tables the report shows
    cells = json.dumps([signals, D.SCORING_RULES], ensure_ascii=False).lower()
    assert not [w for w in METHOD_NAMES if w in cells] and not split_jargon(cells)
    assert not [r["text"] for f in figs.values() for r in f.rows if split_jargon(r["text"])]
    assert {r["fill"] for f in figs.values() for r in f.rows} | {r["stroke"] for f in figs.values() for r in f.rows} \
        <= set(F.PALETTE)
    assert no_version_story("\n".join(r["text"] for f in figs.values() for r in f.rows))


def test_figure_labels_fit():
    # every label fits its box and its figure, measured as wide as the local preview draws it (wider than the report's
    # font); skipped without the fonts (macOS ships them) or Pillow
    width = label_width()
    if width is None:
        print("skip test_figure_labels_fit: no Arial fonts or Pillow")
        return
    import report_figures as F
    if (D.RESULTS / f"{D.S31}_t0.jsonl").exists():
        figs = F.draw_all(F.numbers())
    else:  # without results/: the diagrams only
        figs = {k: build() for k, (build, needs) in F.FIGURES.items() if not needs}
    figs |= D.table_figures()  # the drawn tables: their cells too
    bad = {k: F.label_overflows(f, width) for k, f in figs.items()}
    assert not any(bad.values()), {k: v for k, v in bad.items() if v}


def label_width():
    """How wide the preview draws a label, in design units: Arial metrics + 10% (symbols such as ① from Arial
    Unicode, CJK a full em). None without the fonts or Pillow."""
    fonts = Path("/System/Library/Fonts/Supplemental")
    paths = {"normal": fonts / "Arial.ttf", "bold": fonts / "Arial Bold.ttf", "symbols": fonts / "Arial Unicode.ttf"}
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    if not all(p.exists() for p in paths.values()):
        return None
    cache = {}

    def font(kind: str, size: float):
        """The font at 10x the size (cached): lengths measured on it and divided by 10 keep fractional sizes."""
        key = (kind, round(size * 10))
        if key not in cache:
            cache[key] = ImageFont.truetype(str(paths[kind]), key[1])
        return cache[key]

    def width(text: str, size: float, weight: str) -> float:
        # a CJK character (above U+2E80) is a full em; other characters past Latin-1 come from Arial Unicode
        w = sum(size if ord(ch) > 0x2E80 else font("symbols" if ord(ch) > 0xFF else weight, size).getlength(ch) / 10
                for ch in text)
        return 1.10 * w

    return width


def no_version_story(text: str) -> bool:
    """The report shows one model and one training run: no v1/v2/v3 besides the names of real files and W&B objects
    (the training data artifact, its stats files, an artifact's version in a URL, a saved view's ID in a URL)."""
    for name in ("sft-mix-v3.1", "mix_v3_stats", "sft_measure_v31"):
        text = text.replace(name, "")
    # artifact versions in URLs (/v0/) and saved views' IDs (?nw=v699ckl9v6u) are dropped; any v1, v2, v3... left is a
    # version story
    return re.search(r"\bv\d", re.sub(r"/v\d+/|nw=\w+", "/", text)) is None


def test_japanese_report():
    # the Japanese report (--lang ja) is the English one translated: the same blocks, panels and links in the same
    # order; every text, table cell and figure label translated (report_ja.json), keeping its English's numbers, URLs
    # and link placeholders; figure labels no taller than the English and fitting their boxes. Then back to English.
    import report_figures as F
    import report_i18n as I
    en = D.outline(D.blocks("abc123", "ent/report-figure-x"))
    try:
        D.use_language("ja")
        assert D.TITLE and D.SNAPSHOT.name == "report_outline.ja.local.json" and D.OLD_TITLES == ()
        ja = D.outline(D.blocks("abc123", "ent/report-figure-x"))
        if (D.RESULTS / f"{D.S31}_t0.jsonl").exists():  # the charts and tables need results/
            figs = F.draw_all(F.numbers())
            D.report_tables(D.signals_table())
        else:  # without results/: the diagrams only
            figs = {k: build() for k, (build, needs) in F.FIGURES.items() if not needs}
        figs |= D.table_figures()  # the drawn tables, their cells in Japanese
        width = label_width()
        if width is not None:
            bad = {k: F.label_overflows(f, width) for k, f in figs.items()}
            assert not any(bad.values()), {k: v for k, v in bad.items() if v}
        found = I.problems(D.TR) + I.problems(F.LABELS) + I.extra_lines(F.LABELS)
        assert not found, found[:20]
    finally:
        D.use_language("en")
    assert D.TR is None and F.LABELS is None and D.SNAPSHOT.name == "report_outline.local.json"

    def shape(lines):  # each block: its type (indented when a collapsed heading holds it), its links' URLs (in any
        # order: Japanese word order moves them) and a panel grid's panels, in order, with their tables
        out = []
        for line in lines:
            kind, _, rest = line.partition(": ")
            grid = r"\b(?:CustomChart|WeavePanelSummaryTable)\(\w*\)|\bLinePlot\b"  # a line plot's title is translated
            out.append((kind, sorted(re.findall(r"\]\((https?://[^)\s]+)\)", rest)),
                        re.findall(grid, rest) if kind.strip() == "PanelGrid" else []))
        return out

    # its own layout, from the user's edits in W&B's editor (report_ja.json): the English outline less the blocks it
    # leaves out (each omitted text is one block of the English report), with the collapsed sections' blocks under their
    # heading
    d = I.load()
    esc = lambda s: s.replace("$", "\\$").replace("~", "\\~")  # noqa: E731  - as raw_md() escapes
    for t in d["omit"]:
        assert sum(line in (f"MarkdownBlock: {esc(t)}", f"MarkdownBlock: *{esc(t)}*") for line in en) == 1, t[:60]
    assert d["collapse"] and all(f"H2: {t}" in en for t in d["collapse"])
    omitted = {f"MarkdownBlock: {x}" for t in d["omit"] for x in (esc(t), f"*{esc(t)}*")}
    expected, under = [], False
    for line in en:
        if line in omitted:
            continue
        if line.split(": ")[0] in ("H1", "H2", "HorizontalRule"):  # a new section: collapsed or not
            under = line.startswith("H2: ") and line[4:] in d["collapse"]
        elif under and not line.startswith(" "):
            line = "    " + line
        expected.append(line)
    assert len(ja) == len(expected) and shape(ja) == shape(expected)
    # the Japanese report never says アシスタント (the user's rule): the agent is エージェント, the chat role モデル
    assert "アシスタント" not in json.dumps(d, ensure_ascii=False)
    # the closing summary: the user's 「本記事では」, three sentences
    summary = next(v for k, v in d["text"].items() if k.startswith("This report builds"))
    assert summary.startswith("本記事では") and summary.count("。") == 3
    # nor 工場 (the user's rule: 製造 or 製造業), but in the database's names: the plants', 工場名 / 工場ID and the table
    # 工場, which the figures show as it is and the text only as code (`工場`). The unseen manufacturing set is
    # BIRD製造業, apart from 製造業テスト
    names = r"東京第一工場|名古屋工場|大阪工場|福岡工場|仙台工場|工場名|工場ID|`工場`"
    texts = [v for sec in ("text", "figures") for v in d[sec].values() if isinstance(v, str)]
    assert not [v for v in texts if "工場" in re.sub(names, "", v)]
    assert any("製造業テスト" in v for v in texts) and any("BIRD製造業" in v for v in texts)
    # each of the training run's chart titles: the Japanese, then its English in brackets (勾配ノルム (Gradient norm)), a
    # unit inside them after a comma (ピークGPUメモリ (Peak GPU memory, bytes))
    titles = [t for line in en for t in re.findall(r"LinePlot\(([^()]*(?:\([^()]*\))?)\)", line)]
    assert len(titles) == 7, titles
    for t in titles:
        english = re.sub(r" \((.*)\)$", r", \1", t)
        ja_title = d["text"][t]
        assert ja_title.endswith(f" ({english})") and re.search(r"[^\x00-\x7f]", ja_title[:-len(english) - 3]), ja_title


def test_rescore_finds_any_test_set():
    """A result file's test set comes from its name; a fixed list once sent bird_dev_ja_flagged to the factory test."""
    import rescore_lenient as R
    # its split_of only accepts a test set that has a file in DATA: point DATA at empty stand-ins, then put it back
    old = R.DATA
    with tempfile.TemporaryDirectory() as d:
        R.DATA = Path(d)
        try:
            for s in ("bird_dev_ja", "bird_dev_ja_flagged", "factory_probe"):
                (Path(d) / f"{s}.jsonl").touch()
            assert R.split_of("sft-qwen38-27b-glossary-n3-bird_dev_ja_flagged_t0") == "bird_dev_ja_flagged"
            assert R.split_of("qwen3.8-27b-glossary-n3-bird_dev_ja_t0") == "bird_dev_ja"
            assert R.split_of("sft-qwen38-27b-glossary-n3-factory_probe_t2") == "factory_probe"
            assert R.split_of("gpt-oss-120b-glossary-n3_t1") == "factory_eval"
        finally:
            R.DATA = old


def test_flagged_dev_stats():
    """The clean-vs-flagged p-value (flagged_dev_report.py) matches statsmodels' StratifiedTable.test_null_odds
    (correction=True) on a fixed table; the 95% interval matches run_eval.py's for 13/43."""
    from flagged_dev_report import cmh_p, wilson
    # per BIRD difficulty level: (flagged right, flagged total, clean right, clean total)
    counts = {"simple": (5, 15, 500, 839), "moderate": (6, 18, 150, 423), "challenging": (2, 10, 27, 218)}

    def recs(level, right, n):
        """n records of one difficulty level, the first `right` of them correct."""
        return [{"category": level, "correct": i < right} for i in range(n)]

    flagged = [r for lv, (fr, fn, _, _) in counts.items() for r in recs(lv, fr, fn)]
    clean = [r for lv, (_, _, cr, cn) in counts.items() for r in recs(lv, cr, cn)]
    # statsmodels' p-value for this table, written in: the test itself doesn't need statsmodels
    assert abs(cmh_p(flagged, clean) - 0.30446242058753514) < 1e-9
    lo, hi = wilson(13, 43)
    assert (round(lo, 3), round(hi, 3)) == (0.186, 0.451)


if __name__ == "__main__":  # every test_ function, in file order; the first failing assert stops the run
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL REPORT TESTS PASSED")
