"""Offline checks for the report's evidence: repeated runs grouped per configuration, serving cost math, and the SQL
error classifier. No API key or network needed.

Run: python tests/test_report.py

Two reports: build_report.py writes results/report.md (the long analysis); build_deck_report.py builds the W&B Report
the demo is presented from, its figures drawn by W&B custom charts from report_figures.py. These tests pin the rules
behind their numbers (a configuration judged on the mean of its runs, the test set read from the file name, the cost
formulas), the deck's structure, and that nothing self-hosted shows. Also covered: the training-data checks
(tool_errors.py, make_sft_v2.realias) and the statistics of the flagged BIRD questions. A few tests need results/
(make results) or the macOS Arial fonts, and skip without them.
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
import build_report as R  # noqa: E402
import tool_errors as T  # noqa: E402
from ja_sql.serving import capacity_level, costs  # noqa: E402

# The W&B Report shows the W&B Inference runs only: no GPU vendor, and no trace of the earlier self-hosted runs
SELF_HOSTED = ("nebius", "h200", "vllm", "external gpu vendor", "the vm")


def self_hosted_words(text: str) -> list[str]:
    """The SELF_HOSTED words a text contains, in any case."""
    return [w for w in SELF_HOSTED if w in text.lower()]


def trial(config: str, t: int, saving: float, automation: float, meets: bool = True) -> dict:
    """One run's entry, shaped like build_report.config_entry's, with made-up measures."""
    chosen = {"automation_rate": automation, "wrong_rate": 0.0, "escalation_rate": 1 - automation,
              "threshold": 1.0, "meets_target": meets}
    return {"name": f"{config}_t{t}", "config": config, "n": 117, "accuracy": automation, "chosen": chosen,
            "value": {"monthly_saving_yen": saving}, "usd": 0.001, "noguard": chosen, "judge": None,
            "guard": {"blocked": 0, "prevented": 0, "false_alarms": 0, "missed": 0}}


def test_recommendation_uses_the_configuration_mean():
    # A has the single best run (400) but the lower mean; the recommendation must not pick a lucky run.
    configs = [trial("A-n3", 0, 100, 0.5), trial("A-n3", 1, 100, 0.5), trial("A-n3", 2, 400, 0.9),
               trial("B-n3", 0, 250, 0.7), trial("B-n3", 1, 250, 0.7), trial("B-n3", 2, 250, 0.7)]
    groups = R.group_trials(configs)
    assert [g["trials"] for g in groups] == [3, 3]
    a = next(g for g in groups if g["name"] == "A-n3")
    assert a["saving"] == {"mean": 200, "min": 100, "max": 400}
    assert R.best_group({"groups": groups})["name"] == "B-n3"
    # a configuration with one run that misses the limit is not deployable, even with a better mean
    configs.append(trial("C-n3", 0, 999, 0.95, meets=False))
    configs.append(trial("C-n3", 1, 999, 0.95, meets=True))
    assert R.best_group({"groups": R.group_trials(configs)})["name"] == "B-n3"


def test_names_and_formatting():
    """Result-file names -> configuration, label, test set, preset and evaluation name; and how numbers print."""
    assert R.config_of("vllm-gpt-oss-120b-glossary-n3_t1") == "vllm-gpt-oss-120b-glossary-n3"
    assert R.label("vllm-gpt-oss-120b-glossary-n3") == "gpt-oss-120b + glossary"
    assert R.label("gpt-oss-120b-glossary-n3") == "gpt-oss-120b + glossary · W&B Inference"  # never the same row label
    # the test set comes from the name: any suffix after -n<k> (a fixed list sent the flagged set to the factory test)
    assert R.split_of("gpt-oss-120b-glossary-n3-bird_dev_ja_flagged_t0") == "bird_dev_ja_flagged"
    assert R.split_of("sft-qwen38-27b-glossary-n3-factory_probe_t2") == "factory_probe"
    assert R.split_of("vllm-gpt-oss-120b-glossary-n3_t1") == "factory_eval"
    assert R.preset_of("vllm-gpt-oss-120b-glossary-n3") == "vllm-gpt-oss-120b"
    assert R.preset_of("vllm-qwen3-4b-sft-n3") == "vllm-qwen3-4b-sft"
    assert R.eval_name("vllm-qwen3-4b-sft-n3_t0") == "vllm-qwen3-4b-sft-n3-t0"
    assert R.rng({"mean": 0.897, "min": 0.889, "max": 0.906}) == "89.7% (88.9%–90.6%)"
    assert R.rng({"mean": 0.0, "min": 0.0, "max": 0.0}) == "0.0%"
    assert R.usd(0.000754) == "$0.00075" and R.usd(0.0029) == "$0.0029"
    assert R.times(5239.4) == "5,200"
    by = {"quarter": {"n": 36, "acc_a": 0.64, "acc_b": 1.0}, "topk": {"n": 4, "acc_a": 0.25, "acc_b": 1.0},
          "rate": {"n": 9, "acc_a": 0.11, "acc_b": 0.33}}
    assert R.gained(by) == ["quarter", "topk"]  # by questions gained, not by the lowest starting accuracy


# A made-up serving benchmark: per concurrency level, throughput (tokens/s), p95 latency (s) and errors
LEVELS = [{"concurrency": c, "total_tokens_per_s": t, "output_tokens_per_s": t / 6, "e2e_p95_s": p, "errors": e,
           "input_share": 0.8} for c, t, p, e in ((1, 1000, 1.0, 0), (64, 13000, 6.0, 0), (128, 15000, 12.0, 0),
                                                   (256, 16000, 7.0, 3))]


def test_serving_costs():
    """serving.costs: capacity is the busiest level within the latency SLO and without errors; from it, the cost per
    1M tokens self-hosted and serverless, the break-even volume and the customer's monthly cost."""
    cap = capacity_level(LEVELS, slo_s=8)
    assert cap["concurrency"] == 64  # 128 is over the SLO; 256 had errors
    s = costs(LEVELS, 8, gpu_usd_per_hour=3.6, price=[0.03, 0.17], tokens_per_question=10_000,
              questions_per_month=1000)
    assert abs(s["selfhosted_usd_per_m_tokens_at_capacity"] - 3.6 / (13000 * 3600) * 1e6) < 1e-12
    blended = 0.03 * 0.8 + 0.17 * 0.2
    assert abs(s["serverless_usd_per_m_tokens_same_mix"] - blended) < 1e-12
    assert abs(s["breakeven_tokens_per_day"] - 3.6 * 24 / (blended / 1e6)) < 1e-3
    assert s["breakeven_within_capacity"] == (s["breakeven_tokens_per_day"] <= 13000 * 86400)
    assert s["capacity_is_lower_bound"] is False
    assert abs(s["customer_monthly_usd_serverless"] - 10_000 * 1000 * blended / 1e6) < 1e-9
    # a measured cost per question (the evaluation's real token mix) wins over the benchmark's blend
    # (positional: levels, SLO, GPU $/hour, GPUs, price, tokens per question, questions a month)
    s2 = costs(LEVELS, 8, 3.6, 1, [0.03, 0.17], 10_000, 1000, usd_per_question=0.00075)
    assert abs(s2["customer_monthly_usd_serverless"] - 0.75) < 1e-9
    # nothing within the SLO: no capacity and no cost claims
    assert "capacity_total_tokens_per_s" not in costs(LEVELS, 0.5, 3.6)
    # capacity at the highest level tested is only a lower bound
    assert costs(LEVELS[:2], 8, 3.6)["capacity_is_lower_bound"] is True


# A factory-like schema (table -> columns) for the classifier
TABLES = {"生産実績": {"生産ID", "工場ID", "生産日", "生産数", "不良数"}, "工場": {"工場ID", "工場名"},
          "停止記録": {"記録ID", "設備ID", "原因", "停止分"}, "設備": {"設備ID", "工場ID"}}


def test_classify_sql_errors():
    """tool_errors.classify: why a run_sql call failed, read from the query's aliases and the schema."""
    q = 'SELECT SUM(f."不良数") FROM "生産実績" a JOIN "工場" f ON a."工場ID" = f."工場ID"'
    assert T.aliases(q) == {"生産実績": "生産実績", "a": "生産実績", "工場": "工場", "f": "工場"}
    # f is 工場, but 不良数 is a column of 生産実績
    assert T.classify(q, "ERROR: OperationalError: no such column: f.不良数", TABLES) == "column_on_wrong_table"
    q2 = 'SELECT SUM(x."不良数") FROM "生産実績" a WHERE a."生産日" > 1'
    assert T.classify(q2, "ERROR: OperationalError: no such column: x.不良数", TABLES) == "undefined_alias"
    assert T.classify(q, "ERROR: OperationalError: no such column: a.品質", TABLES) == "unknown_column"  # in no table
    assert T.classify(q, 'ERROR: OperationalError: near "SELEC": syntax error', TABLES) == "other"
    assert T.aliases('SELECT * FROM "工場" WHERE 1') == {"工場": "工場"}  # WHERE is not an alias


def test_training_check():
    """tool_errors.training_check: examples with a failed query, those that recover from it (a working query after
    the failed one), and the table each alias names."""
    def call(i, sql):
        """A run_sql tool call as a training row holds it."""
        return {"id": f"c{i}", "type": "function", "function": {"name": "run_sql", "arguments": json.dumps({"sql": sql})}}
    # one example with a working query; one whose first query fails and the second works
    rows = [
        {"messages": [{"role": "assistant", "tool_calls": [call(1, 'SELECT * FROM "倉庫" s')]},
                      {"role": "tool", "tool_call_id": "c1", "content": "{}"}]},
        {"messages": [{"role": "assistant", "tool_calls": [call(1, 'SELECT * FROM "倉庫" s JOIN "商品" i')]},
                      {"role": "tool", "tool_call_id": "c1", "content": "ERROR: no such column"},
                      {"role": "assistant", "tool_calls": [call(2, 'SELECT * FROM "倉庫" s')]},
                      {"role": "tool", "tool_call_id": "c2", "content": "{}"}]},
    ]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "train.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        out = T.training_check(p)
    assert out["examples"] == 2 and out["with_failed_query"] == 1 and out["with_recovery"] == 1
    assert out["alias_tables"] == {"s": "倉庫", "i": "商品"} and out["aliases_consistent"] is True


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


def test_v3_section():
    # every model x test set cell comes from the right group; lenient numbers, paired tests and the cascade read
    # in the right order
    def g(acc, auto, n=100, trials=1, wrong=0.0):
        """A group's measures, the same in every run (mean = min = max)."""
        st = lambda x: {"mean": x, "min": x, "max": x}  # noqa: E731
        return {"accuracy": st(acc), "automation": st(auto), "wrong": st(wrong), "n": n, "trials": trials}
    student, base, big = R.V3_STUDENT, R.V3_ROWS[0][0], R.V3_LARGE
    m = "manufacturing_ja"
    # made-up evidence, keyed (configuration, test set): strict scores, then the lenient ones that differ
    groups = {(student, "factory_eval"): g(0.85, 0.80, 117, 3), (R.V3_ROWS[1][0], "factory_eval"): g(0.826, 0.826, 117, 3),
              (f"{student}-{m}", m): g(0.48, 0.30, 560), (f"{base}-{m}", m): g(0.18, 0.0, 560),
              (f"{big}-{m}", m): g(0.32, 0.20, 560)}
    lenient = dict(groups) | {(f"{student}-{m}", m): g(0.49, 0.31, 560, wrong=0.01),
                              (f"{big}-{m}", m): g(0.50, 0.40, 560, wrong=0.005)}
    casc = {m: {"automation": {"mean": 0.45}, "wrong": {"mean": 0.005}, "large_model_share": {"mean": 0.6},
                "all_meet": True, "runs": 1}}
    # paired tests: the student against the model before fine-tuning, and against gpt-oss-120b
    lp = [{"a": f"{base}-{m}_t0", "b": f"{student}-{m}_t0", "acc_a": 0.26, "acc_b": 0.49, "diff_b_minus_a": 0.23,
           "mcnemar_p": 1e-9, "bootstrap_ci": [0.2, 0.26], "only_a_right": 5, "only_b_right": 130},
          {"a": f"{big}-{m}_t0", "b": f"{student}-{m}_t0", "acc_a": 0.504, "acc_b": 0.489, "diff_b_minus_a": -0.014,
           "mcnemar_p": 0.58, "bootstrap_ci": [-0.061, 0.030], "only_a_right": 84, "only_b_right": 76}]
    ev = {"v3": {"groups": groups, "lenient_groups": lenient, "cascades": casc, "lenient_cascades": casc,
                 "lenient_paired": lp, "mix": {"spider/kept": 6997, "bird/kept": 7896},
                 "training": {"train_conversations": 15629, "dropped_long_examples": 94}}, "paired": []}
    t = R.v3_text(ev)
    rows = t["table"].splitlines()
    assert rows[0].startswith("| Accuracy: strict / lenient | Factory calendar (117 × 3) | Manufacturing"), rows[0]
    v3row = next(r for r in rows if r.startswith("| Student v3"))
    assert "85.0% / 85.0%" in v3row and "48.0% / 49.0%" in v3row and v3row.endswith("– |"), v3row
    assert "Manufacturing (BIRD works_cycles, beer_factory) (lenient): v3 49.0% against 26.0%" in t["results"], t["results"]
    assert "gpt-oss-120b 50.4% (-1.4 points for v3, 95% CI -6.1 to +3.0, p = 0.58" in t["results"], t["results"]
    assert "15,629 conversations" in t["intro"] and "Cascade" not in t["results"]  # gates are section 7
    assert R.v3_text({"v3": None})["table"] == ""


def test_gate_section():
    # the gate table reads each policy x test set; the bottom line gains the gate only when it beats the large model
    # m(): one policy's measures on one test set (ok=False: over the limit in a run, marked in the table)
    m = lambda a, w, ok=True: {"automation": a, "wrong": w, "all_meet": ok, "runs": 1}  # noqa: E731
    summ = {"large-only": {"factory_eval": m(0.897, 0.0), "bird_dev_ja": m(0.0, 0.0)},
            "agree, else large": {"factory_eval": m(0.943, 0.0), "bird_dev_ja": m(0.233, 0.028, False)},
            "agree, both unanimous": {"factory_eval": m(0.766, 0.0), "bird_dev_ja": m(0.146, 0.0088),
                                      "manufacturing_ja": m(0.125, 0.0179, False)}}
    ev = {"gate": {"summary": summ, "max_wrong_rate": 0.01, "chosen": "agree, both unanimous", "choose_on": "bird_dev_ja"}}
    t = R.gate_text(ev)
    rows = t["table"].splitlines()
    assert rows[0].startswith("| Safe automation · wrong | Factory calendar |"), rows[0]
    assert any(r.startswith("| Same rows, else gpt-oss-120b alone when sure | 94.3% · 0.0%") for r in rows), rows
    assert any("(chosen on BIRD dev)" in r and "14.6% · 0.9%" in r for r in rows), rows
    assert "12.5% · 1.8% ✗" in t["table"]
    assert "| gpt-oss-120b alone (its own samples agree) | 89.7% · 0.0% | – | 0% |" in t["table"], t["table"]
    assert "94.3% of factory questions go out automatically" in t["bottom"]
    assert "manufacturing 12.5% at 1.8% wrong" in t["results"], t["results"]
    assert R.gate_text({"gate": None})["bottom"] == ""


def test_deck_report_follows_the_deck():
    # the W&B Report tells the deck's story from the agenda to "Thank you!", one section per slide; every figure is a
    # W&B custom chart over the figures run, and the training run's curves are native W&B charts over that run itself;
    # no screenshots, no markdown tables, nothing self-hosted (SELF_HOSTED)
    import wandb_workspaces.reports.v2 as wr
    import report_figures as F
    blocks = D.blocks("abc123", "ent/report-figure-x")  # built offline: a made-up figures run ID and chart preset
    assert isinstance(blocks[0], wr.H2) and blocks[0].text == "Agenda"  # no cover block before the agenda
    parts = [b.text for b in blocks if isinstance(b, wr.H1)]
    assert parts == ["Project overview", "Part 1: The agent and the fine-tuned model", "Part 2: Evaluations and results",
                     "Part 3: Business and cost", "Part 4: Benefits of CoreWeave Forge",
                     "Final Remarks", "Thank you!"], parts
    slides = [b.text for b in blocks if isinstance(b, wr.H2)]
    assert len(slides) == 23 and slides[-1] == "What we'd do next", slides
    assert not any(s.startswith("Inference architecture") for s in slides)  # taken out for now
    assert "What changed from the plan, and why" not in slides and "Product feedback" not in slides
    glossary, guardrail = "The glossary: what 年度 means, in six lines", "年度 guardrail: agreeing on the wrong period escalates"
    assert slides.index(glossary) < slides.index(guardrail)  # the terms are explained before the guardrail uses them
    # the artifact block opens on Overview whatever tab it's given: the lineages are links to the lineage pages
    assert not any(isinstance(b, wr.WeaveBlockArtifact) for b in blocks)
    assert D.LINEAGE.endswith("/lineage") and D.LORA_LINEAGE.endswith("/lineage")
    assert no_version_story("\n".join(str(b.text) for b in blocks if hasattr(b, "text")))
    grids = [g for g in blocks if isinstance(g, wr.PanelGrid)]
    assert not any(isinstance(p, wr.MediaBrowser) for g in grids for p in g.panels)
    charts = [g for g in grids if isinstance(g.panels[0], wr.CustomChart)]
    # three training rows as W&B tables (not markdown tables), one per row, over the figures run
    tables = [g for g in grids if isinstance(g.panels[0], wr.WeavePanelSummaryTable)]
    rows = F.training_rows()  # empty without the local copy of the dataset Artifact: then no tables
    assert [g.panels[0].table_name for g in tables] == [D.ROW_TABLE.format(r["source"]) for r in rows]
    assert len(rows) in (0, 3) and all(len(g.panels) == 1 and g.hide_run_sets
                                       and g.runsets[0].filters == "Metric('ID') == 'abc123'" for g in tables)
    assert all(r["turns"][0][1] == "tools" and r["turns"][1][1] == "system" for r in rows)  # as the model saw them
    # the one native chart grid: the training run's own curves, over the training run
    native = [g for g in grids if g not in charts and g not in tables]
    assert len(native) == 1 and all(isinstance(x, wr.LinePlot) for x in native[0].panels), native
    assert native[0].runsets[0].filters == f"ID == '{F.TRAINING_RUN}'" and len(native[0].panels) == 6
    assert sorted(g.panels[0].query["summaryTable"]["tableKey"] for g in charts) == sorted(F.SIZES)
    assert all(g.panels[0].chart_name == "ent/report-figure-x" and g.hide_run_sets
               and g.runsets[0].filters == "Metric('ID') == 'abc123'" for g in charts)
    assert all(3 <= g.panels[0].layout.h <= 14 for g in charts)  # each figure fits on one screen
    text = "\n".join(str(b.text) for b in blocks if hasattr(b, "text"))
    assert "|---" not in text and not self_hosted_words(text), self_hosted_words(text)
    md = "\n".join(b.text for b in blocks if isinstance(b, wr.MarkdownBlock))
    assert "\\$0.00082" in md and "\\~380" in md and "$" not in md.replace("\\$", "")  # no inline math


def test_figures():
    # the diagrams draw at their registered sizes, inside their frames, and show nothing self-hosted
    import report_figures as F
    for key, (build, needs) in F.FIGURES.items():
        if needs:  # the charts need the logged numbers: test_deck_numbers draws them
            continue
        fig = build()
        assert (fig.w, fig.h) == F.SIZES[key], key
        assert all(0 <= r["x"] <= fig.w and 0 <= r["y"] <= fig.h for r in fig.rows), key
        assert not any(self_hosted_words(r["text"]) for r in fig.rows), key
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


def test_deck_numbers():
    # the report's numbers (its text and charts) match the logged results; needs results/ (make results)
    if not (D.RESULTS / f"{D.S31}_t0.jsonl").exists():
        print("skip test_deck_numbers: no results/ (make results)")
        return
    D.check()  # exits if a number written in the report's text differs from the results
    import report_figures as F
    figs = F.draw_all(F.numbers())
    assert sorted(figs) == sorted(F.SIZES)
    assert not any(self_hosted_words(r["text"]) for f in figs.values() for r in f.rows)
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
    (the training data artifact, its stats files, an artifact's version in a URL)."""
    for name in ("sft-mix-v3.1", "mix_v3_stats", "sft_measure_v31"):
        text = text.replace(name, "")
    # artifact versions in URLs (/v0/) are dropped; any v1, v2, v3... left is a version story
    return re.search(r"\bv\d", re.sub(r"/v\d+/", "/", text)) is None


def test_rescore_finds_any_test_set():
    """A result file's test set comes from its name; a fixed list once sent bird_dev_ja_flagged to the factory test."""
    import rescore_lenient as R  # this R is rescore_lenient (the module-level R is build_report)
    # its split_of only accepts a test set that has a file in DATA: point DATA at empty stand-ins, then put it back
    old = R.DATA
    with tempfile.TemporaryDirectory() as d:
        R.DATA = Path(d)
        try:
            for s in ("bird_dev_ja", "bird_dev_ja_flagged", "factory_probe"):
                (Path(d) / f"{s}.jsonl").touch()
            assert R.split_of("vllm-qwen3-4b-sft-v3-1-glossary-n3-bird_dev_ja_flagged_t0") == "bird_dev_ja_flagged"
            assert R.split_of("vllm-qwen3-4b-glossary-n3-bird_dev_ja_t0") == "bird_dev_ja"
            assert R.split_of("vllm-qwen3-4b-sft-v3-1-glossary-n3-factory_probe_t2") == "factory_probe"
            assert R.split_of("vllm-gpt-oss-120b-glossary-n3_t1") == "factory_eval"
        finally:
            R.DATA = old


def test_flagged_dev_stats():
    """The clean-vs-flagged p-value (on the dataset card) matches statsmodels' StratifiedTable.test_null_odds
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
