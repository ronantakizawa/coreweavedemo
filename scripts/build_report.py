"""Build results/report.md: the full analysis, business first, with every number rebuilt from the logged results.

The W&B Report is the presentation's version of it (slides 1-35 of the deck), built by build_deck_report.py; this is
the long form, with every configuration, run and caveat.

Every number in the text comes from the evidence: repeated evaluations are reported as a mean with their range,
and the recommendation is made on configurations, never on a single lucky run.

Run it last, after the evaluations, cascade_report.py, compare.py, selfhosted/bench_serving.py and tool_errors.py.
The real-data and safety-gate sections also read results/lenient/ (rescore_lenient.py) and results/gate/
(gate_report.py); production monitoring reads the simulated traffic (simulate_traffic.py), and the fine-tuning section
the failures mined from it (mine_failures.py). On a fresh clone, `make report` downloads all of results/ from W&B
Artifacts (fetch_inputs.py) and runs this with --offline.

How it works: evidence() reads every input once into one dict, findings() writes each section's text from it, and
markdown() puts the sections in order. A missing input leaves its section with a line naming the script to run (or
leaves it empty), so a partial results/ still builds. The business math (threshold choice, monthly saving) is
ja_sql.business, the same code the cascade and gate replays and the console's Business case page use, so their
numbers agree. That page (app/pages/1_Business_case.py) and tests/test_report.py import this file's naming helpers
(config_of, label, split_of).

Usage:
  python scripts/build_report.py               # write results/report.md, training numbers from the W&B runs
  python scripts/build_report.py --offline     # no W&B calls at all (training numbers left out)
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from _common import DATA, ENTITY, PROJECT, RESULTS, ROOT, read_jsonl, require_entity
from ja_sql.business import guard_effect, load_assumptions, summarize
from ja_sql.serving import costs, load_gpu_price
from tool_errors import training_check

TITLE = "Japanese analytics assistant: benchmark experiments report"
# The repeat number at the end of a results file's name: ...-n3_t2 is the third run (t0, t1, t2) of a configuration
TRIAL = re.compile(r"_t(\d+)$")
# Question categories (each record's "category", set by the question generator) -> their names in the text
CATEGORY = {"fiscal_year": "年度 (fiscal year)", "half_year": "上期/下期 (half year)", "quarter": "四半期 (quarter)",
            "reiwa": "令和 (era year)", "calendar_year": "calendar year", "rate": "rate", "topk": "top-k"}


# ---------- evidence from results/ (and W&B for training) ----------

# The report's test sets besides the factory test: build_mix.py's three v3 test sets, on Spider and BIRD databases
# kept out of training (one exception: see build_mix.py), and factory_probe, new phrasings on the factory database
# (make_measure_examples.py --probe). Their results carry the name, e.g. ...-n3-bird_dev_ja_t0
SPLITS = {"manufacturing_ja": "Manufacturing (BIRD works_cycles, beer_factory)",
          "spider_dev_ja": "Spider dev (human Japanese)", "bird_dev_ja": "BIRD dev (translated)",
          "factory_probe": "Measure probe (factory, new phrasings)"}


def split_of(stem: str) -> str:
    """The test set of a result file: <config>-n<k>-<split>_t<trial>; the factory test has no split suffix. Any suffix
    is a test set: a fixed list sent bird_dev_ja_flagged to the factory test (as it once did in rescore_lenient.py)."""
    # -n<k>- and then a suffix without hyphens (\w: letters, digits, _) up to the end: -n3-bird_dev_ja -> bird_dev_ja
    m = re.search(r"-n\d+-(\w+)$", config_of(stem))
    return m.group(1) if m else "factory_eval"


def eval_files(split: str = "factory_eval") -> list[Path]:
    """The result files of one test set (by default the factory test): one per configuration and run. TRIAL keeps
    only names that end in _t<k>, which the glob alone doesn't guarantee."""
    return sorted(p for p in RESULTS.glob("*_t*.jsonl") if TRIAL.search(p.stem) and split_of(p.stem) == split)


def config_of(stem: str) -> str:
    """vllm-gpt-oss-120b-glossary-n3_t1 -> vllm-gpt-oss-120b-glossary-n3 (the configuration, without the trial)."""
    return TRIAL.sub("", stem)


def label(config: str) -> str:
    """A short name for text and tables: vllm-gpt-oss-120b-glossary-n3 -> gpt-oss-120b + glossary. The W&B Inference
    rerun of the same evaluations (no vllm- prefix) is marked, so the two never share a row label."""
    name = re.sub(r"-n\d+$", "", config).removeprefix("vllm-").replace("-glossary", " + glossary")
    return name if config.startswith("vllm-") else f"{name} · W&B Inference"


def preset_of(config: str) -> str:
    """vllm-gpt-oss-120b-glossary-n3 -> vllm-gpt-oss-120b (the served model's preset)."""
    return re.sub(r"(-glossary)?-n\d+$", "", config)


def gained(by_category: dict, top: int = 2) -> list[str]:
    """Categories with the most questions gained from a to b (n x accuracy change), largest first."""
    gain = {k: v["n"] * (v["acc_b"] - v["acc_a"]) for k, v in by_category.items()}
    # only real gains: the list can be shorter than top
    return [k for k in sorted(gain, key=lambda k: -gain[k])[:top] if gain[k] > 0]


def cat(k: str) -> str:
    """A question category's name in the text (the key itself when CATEGORY has no name for it)."""
    return CATEGORY.get(k, k)


def eval_name(stem: str) -> str:
    """Results file stem -> the evaluation's name in W&B and Weave (..._t0 -> ...-t0).
    tool_errors.json is keyed by these names."""
    return TRIAL.sub(r"-t\1", stem)


def judge_quality(recs: list[dict]) -> dict | None:
    """How well the LLM judge's 'likely wrong' flag matches execution accuracy (wrong = the positive class)."""
    j = [r for r in recs if r.get("judge_flagged") is not None]  # None: the judge didn't run on that answer
    if not j:
        return None
    # tp: flagged and wrong; fp: flagged but right (a false alarm); fn: wrong but not flagged (a miss)
    tp = sum(r["judge_flagged"] and not r["correct"] for r in j)
    fp = sum(r["judge_flagged"] and r["correct"] for r in j)
    fn = sum(not r["judge_flagged"] and not r["correct"] for r in j)
    # precision and recall are None when undefined (nothing flagged, or nothing wrong);
    # "correct" counts the judged answers that were right by execution (fp + tn)
    return {"judged": len(j), "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "false_alarms": fp, "correct": len(j) - tp - fn}


def stats(xs: list) -> dict | None:
    """Mean, min and max of one measure over repeated runs, skipping missing values; None when none is left."""
    xs = [x for x in xs if x is not None]
    return {"mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs)} if xs else None


def group_trials(configs: list[dict]) -> list[dict]:
    """One entry per configuration, over its repeated runs (trials): mean and range of every measure.
    Each run's business measures are at its own chosen threshold (config_entry)."""
    by = {}
    for c in configs:
        by.setdefault(c["config"], []).append(c)  # configuration name (trial suffix removed) -> its runs
    groups = []
    for name, cs in by.items():
        judged = [c["judge"] for c in cs if c["judge"]]
        groups.append({
            "name": name, "label": label(name), "trials": len(cs), "n": cs[0]["n"],
            "accuracy": stats([c["accuracy"] for c in cs]),
            "automation": stats([c["chosen"]["automation_rate"] for c in cs]),
            "wrong": stats([c["chosen"]["wrong_rate"] for c in cs]),
            "escalated": stats([c["chosen"]["escalation_rate"] for c in cs]),
            # a cost only when every run has one, so the mean never quietly leaves a run out
            "usd": stats([c["usd"] for c in cs]) if all(c["usd"] is not None for c in cs) else None,
            "saving": stats([c["value"]["monthly_saving_yen"] for c in cs]),
            # deployable only when every run stays within the wrong-answer limit, not just on average
            "meets_target": all(c["chosen"]["meets_target"] for c in cs),
            # the same with the guardrail off: what confidence alone achieves (the guardrail's ablation)
            "noguard_automation": stats([c["noguard"]["automation_rate"] for c in cs]),
            "noguard_meets_target": all(c["noguard"]["meets_target"] for c in cs),
            # what the guardrail did, as counts summed over the runs
            "guard": {k: sum(c["guard"][k] for c in cs) for k in ("blocked", "prevented", "false_alarms", "missed")},
            # the LLM judge's quality, over the runs that ran the judge
            "judge": {"precision": stats([j["precision"] for j in judged]), "recall": stats([j["recall"] for j in judged]),
                      "runs": len(judged)} if judged else None})
    return groups


def serving_evidence(a: dict) -> list[dict]:
    """Serving benchmarks, re-priced with the current GPU price in selfhosted/gpu_prices.json (the measurements don't change)."""
    out = []
    for p in sorted(RESULTS.glob("serving_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        st = d["setup"]
        platform = st.get("gpu_platform")
        # a benchmark that names its GPU platform is re-priced from the price file; an older one keeps its own price
        gpu_usd = load_gpu_price(ROOT / "selfhosted" / "gpu_prices.json", platform) if platform else st["gpu_usd_per_hour"]
        # costs(levels, latency SLO, $/GPU-hour, GPUs, serverless [input, output] $/1M tokens, tokens per question,
        # questions a month, measured serverless $ per question): capacity, $/1M tokens and break-even volumes
        s = costs(d["levels"], st["slo_s"], gpu_usd, st.get("gpus") or 1, st.get("serverless_price_usd_per_m"),
                  d["summary"].get("tokens_per_question"), a["questions_per_month"], d["summary"].get("usd_per_question"))
        out.append({"preset": st["preset"], "label": label(st["preset"]), "setup": st, "summary": s})
    return out


def training_runs(api) -> list[dict]:
    """Finished training runs in this project, without smoke tests and superseded runs."""
    out = []
    # filters is a MongoDB-style query the W&B server applies: only finished runs whose job type is "train"
    for r in api.runs(f"{ENTITY}/{PROJECT}", filters={"jobType": "train", "state": "finished"}):
        s, c = r.summary, r.config
        # skip tagged smoke tests and superseded runs, and runs that logged no validation result
        if {"smoke", "sandbox-superseded"} & set(r.tags) or s.get("eval/best_loss") is None:
            continue
        # config["data"] is the training data Artifact (e.g. sft-gold:latest). Runs without the key trained on
        # sft-gold, hence the default; the colon keeps sft-gold-v2:... out.
        if not str(c.get("data", "sft-gold:")).startswith("sft-gold:"):
            continue  # this section is about the runs on sft-gold; other datasets (sft-gold-v2) are compared separately
        # median over the logged steps: the summary keeps only the last value, which swings 2x between steps
        # scan_history reads every logged row (unsampled); keys= returns only the rows that have this metric.
        # With an even count, len // 2 takes the upper of the two middle values.
        tps = sorted(h["perf/tokens_per_s_per_gpu"] for h in r.scan_history(keys=["perf/tokens_per_s_per_gpu"])
                     if h.get("perf/tokens_per_s_per_gpu"))
        out.append({"name": r.name, "lora_r": c.get("lora_r"), "seed": c.get("seed"),
                    "grad_ckpt": not c.get("no_grad_ckpt"), "best_loss": s["eval/best_loss"],
                    "tokens_per_s": tps[len(tps) // 2] if tps else None, "mfu": s.get("perf/mfu_median"),
                    "max_mem_gib": s.get("perf/max_mem_gib"), "wall_s": s.get("perf/train_wall_s"),
                    "gpu": c.get("gpu"), "examples": c.get("train_conversations"),
                    "val_examples": c.get("val_conversations"), "model": c.get("model"),
                    "tensor": next((s[k] for k in s.keys() if k.endswith("/tensor_active_pct_mean")), None)})
        # the tensor-core metric is copied in by selfhosted/export_gpu_telemetry.py, under its source's prefix
    return out


def config_entry(p: Path, a: dict) -> dict:
    """The measures of one result file (one configuration, one run)."""
    recs = read_jsonl(p)
    # The same records scored twice with no new model calls (each record keeps its guardrail verdict): guardrail on
    # (the deployable policy) and off (confidence alone). summarize picks the confidence threshold with the most safe
    # automation within the wrong-answer limit.
    g, o = summarize(recs, a, guard="mismatch"), summarize(recs, a, guard="off")
    t = g["chosen"]["threshold"]  # None when no threshold meets the limit; 0.0 is a valid choice
    # what the guardrail blocks among the answers confidence alone would send out at that threshold
    # (when no threshold qualifies, at 1.0: the answers all samples agreed on)
    ge = guard_effect(recs, threshold=1.0 if t is None else t)
    # accuracy counts every right answer, whatever its confidence; "chosen" counts only what goes out automatically
    return {"name": p.stem, "config": config_of(p.stem), "n": len(recs),
            "accuracy": sum(r["correct"] for r in recs) / len(recs),
            "chosen": g["chosen"], "value": g["value"], "usd": g["usd_per_question"],
            "noguard": o["chosen"], "guard": ge, "judge": judge_quality(recs)}


# v3 (pipeline_v3.sh, analyze_v3.sh): the student retrained on real data, every model on every test set
V3_ROWS = [("vllm-qwen3-4b-glossary-n3", "Qwen3-4B, not fine-tuned"),
           ("vllm-qwen3-4b-sft-v2-n3", "Student v2 (our generator's data)"),
           ("vllm-qwen3-4b-sft-v3-glossary-n3", "Student v3 (real data)"),
           ("vllm-qwen3-4b-sft-v3-1-glossary-n3", "Student v3.1 (+ targeted fix)"),
           ("vllm-gpt-oss-120b-glossary-n3", "gpt-oss-120b")]
V3_SPLITS = {"factory_eval": "Factory calendar", **SPLITS}  # the v3 tables' columns, the factory test first
# the configurations named by their row in V3_ROWS
V3_STUDENT, V31_STUDENT, V3_LARGE = V3_ROWS[2][0], V3_ROWS[3][0], V3_ROWS[4][0]


def v3_config(model: str, split: str) -> str:
    """A model's configuration name on a test set: the factory test's results carry no test-set suffix."""
    return model if split == "factory_eval" else f"{model}-{split}"


def v3_evidence(a: dict) -> dict | None:
    """Each model's measures on each test set (mean over runs) and the cascade v3 -> gpt-oss-120b (guardrail on),
    under strict scoring (results/) and lenient scoring (results/lenient/, rescore_lenient.py: an answer whose
    result contains the gold result also counts). None until the v3 student has results."""
    if not any(RESULTS.glob(f"{V3_STUDENT}*_t0.jsonl")):
        return None

    def collect(root: Path) -> tuple[dict, dict, list]:
        """One scoring's evidence from root: groups by (configuration, test set), the v3 cascade's measures per test
        set (guardrail on, stats over its replays), and every paired test in root."""
        groups, cascades = {}, {}
        for split in V3_SPLITS:
            files = [p for p in sorted(root.glob("*_t*.jsonl")) if TRIAL.search(p.stem) and split_of(p.stem) == split]
            for g in group_trials([config_entry(p, a) for p in files]):
                groups[(g["name"], split)] = g
            # the factory test has one cascade replay per repeated run; every other test set ran once, one replay
            reps = (sorted(root.glob("cascade_v3_t*.json")) if split == "factory_eval"
                    else [root / f"cascade_v3_{split}.json"])
            rows = [r for f in reps if f.exists() for r in json.loads(f.read_text())["rows"]
                    if r["config"] == "cascade" and r["guard"] == "mismatch"]
            if rows:
                cascades[split] = {k: stats([r[k] for r in rows]) for k in
                                   ("automation", "wrong", "escalated", "usd_per_question", "monthly_saving_yen",
                                    "large_model_share")} | {"all_meet": all(r["meets_target"] for r in rows),
                                                             "runs": len(rows)}
        paired = [json.loads(p.read_text()) for p in sorted(root.glob("paired_*.json"))]
        return groups, cascades, paired

    out = {}
    # strict scoring; its paired tests are dropped here because evidence() already reads them into ev["paired"]
    out["groups"], out["cascades"], _ = collect(RESULTS)
    lenient = RESULTS / "lenient"
    if lenient.is_dir():
        out["lenient_groups"], out["lenient_cascades"], out["lenient_paired"] = collect(lenient)
        # the factory scores don't change under lenient scoring (checked: identical), so its cascades come from strict
        for k, v in out["cascades"].items():
            out["lenient_cascades"].setdefault(k, v)
    mix = RESULTS / "mix_v3_stats.json"  # the training mix's counts per source (build_mix.py)
    out["mix"] = json.loads(mix.read_text()) if mix.exists() else None
    return out


def evidence(a: dict, api=None) -> dict:
    """Every input of the report, read once. A key stays None (or empty) when its input is missing:

      configs, groups   the factory-test runs: one entry per run (config_entry), one per configuration (group_trials)
      cascade           the first student's cascade replay (cascade_report.json); cascades_v2: the v2 student's
      paired            paired tests of two runs on the same questions (compare.py)
      serving           the serving benchmarks, re-priced (selfhosted/bench_serving.py)
      tool_errors       classified SQL errors and training-data checks (tool_errors.py)
      data_v2           the same training-data check on sft-gold-v2 (make_sft_v2.py's data)
      traffic, mined    simulated production turns (simulate_traffic.py) and the failures mined from them
      training          the first student's training runs, from W&B (None without api, i.e. --offline)
      v3, gate          the real-data students (v3_evidence) and the safety-gate replay (gate_report.py)
    """
    ev = {"configs": [], "groups": [], "cascade": None, "cascades_v2": [], "traffic": None, "mined": None,
          "paired": [], "serving": [], "tool_errors": None, "training": None, "data_v2": None}
    ev["configs"] = [config_entry(p, a) for p in eval_files()]
    ev["groups"] = group_trials(ev["configs"])
    if (RESULTS / "cascade_report.json").exists():
        ev["cascade"] = json.loads((RESULTS / "cascade_report.json").read_text())
    ev["cascades_v2"] = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("cascade_v2_t*.json"))]
    if (DATA / "sft_gold_v2.jsonl").exists():
        ev["data_v2"] = training_check(DATA / "sft_gold_v2.jsonl")
    if (RESULTS / "traffic_log.jsonl").exists():
        log = read_jsonl(RESULTS / "traffic_log.jsonl")
        # per turn: why it was escalated ("answered" if not) and which cascade tier took it ("single" without a
        # cascade); for the deliberately unanswerable questions, whether each one was escalated
        ev["traffic"] = {"turns": len(log), "escalated": sum(bool(r.get("escalated")) for r in log),
                         "reasons": dict(Counter(r.get("escalation_reason") or "answered" for r in log)),
                         "tiers": dict(Counter(r.get("tier", "single") for r in log)),
                         "unanswerable": [bool(r.get("escalated")) for r in log if r.get("category") == "unanswerable"]}
    if (RESULTS / "traffic_failures.jsonl").exists():
        f = read_jsonl(RESULTS / "traffic_failures.jsonl")
        ev["mined"] = {"failures": len(f), "by_type": dict(Counter(x["failure_type"] for x in f))}
    ev["paired"] = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("paired_*.json"))]
    ev["serving"] = serving_evidence(a)
    if (RESULTS / "tool_errors.json").exists():
        ev["tool_errors"] = json.loads((RESULTS / "tool_errors.json").read_text())
    if api is not None:
        ev["training"] = training_runs(api)
    ev["v3"] = v3_evidence(a)
    # the gate replay with the newest student (v3.1 when it has run, else v3)
    gate = next((g for g in (RESULTS / "gate" / "gate-report-v31.json", RESULTS / "gate" / "gate-report.json")
                 if g.exists()), None)
    # the file has no student label, so it comes from the file name. The line reads
    # (report | label) if gate else None: the file is opened only when one was found.
    ev["gate"] = json.loads(gate.read_text()) | {"student_label": "v3.1" if "v31" in gate.name else "v3"} if gate else None
    # The real-data section's training numbers (W&B only): the newest finished train run whose data is an sft-mix-v3
    # Artifact. The prefix also matches sft-mix-v3.1, so the newer of the v3 and v3.1 runs is the one used.
    if ev["v3"] and api is not None:
        runs = [r for r in api.runs(f"{ENTITY}/{PROJECT}", filters={"jobType": "train", "state": "finished"})
                if str(r.config.get("data", "")).startswith("sft-mix-v3")]
        if runs:
            r = max(runs, key=lambda r: r.created_at)
            ev["v3"]["training"] = {k: r.config.get(k) for k in ("train_conversations", "dropped_long_examples")} | {
                "mfu": r.summary.get("perf/mfu_median"), "wall_s": r.summary.get("perf/train_wall_s"), "url": r.url}
    return ev


# ---------- formatting ----------
# pct, yen, usd and rng write a missing value (None) as "-", so a missing input shows as a dash, not an error.

def pct(x) -> str:
    return "-" if x is None else f"{x:.1%}"


def yen(x) -> str:
    if x is None:
        return "-"
    # a negative amount (a loss) is written −¥1,234, with a typographic minus sign (U+2212)
    return f"¥{x:,.0f}" if x >= 0 else f"−¥{-x:,.0f}"


def usd(x) -> str:
    if x is None:
        return "-"
    # under $0.001, five decimals keep two significant digits ($0.00075, not $0.0008)
    return f"${x:.5f}" if abs(x) < 0.001 else f"${x:.4f}"


def times(x: float) -> str:
    """A ratio to two significant figures: 5239.4 -> 5,200."""
    # .2g rounds to two significant figures but may use exponent form ('5.2e+03'); float() and ,.0f undo that
    return f"{float(f'{x:.2g}'):,.0f}"


def rng(st: dict | None, f=pct) -> str:
    """Mean, with the range over repeated runs in brackets when they differ."""
    if st is None:
        return "-"
    # compared as displayed: runs that differ below the display precision show no range
    if f(st["min"]) == f(st["max"]):
        return f(st["mean"])
    return f"{f(st['mean'])} ({f(st['min'])}–{f(st['max'])})"


def counts(d: dict) -> str:
    """{'escalated': 3, 'wrong_result': 2} -> '3 escalated, 2 wrong result'"""
    return ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))


def mean(st: dict | None):
    return None if st is None else st["mean"]


def big(x: float) -> str:
    """Large counts in words: 2,387,761,959 -> 2.4 billion."""
    for div, word in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if x >= div:
            return f"{x / div:.1f} {word}"
    return f"{x:.0f}"


def best_group(ev: dict) -> dict | None:
    """The configuration to recommend: the highest mean monthly saving among those whose every run met the
    wrong-answer limit (never a single lucky run). None when no configuration qualifies."""
    ok = [g for g in ev["groups"] if g["meets_target"]]
    return max(ok, key=lambda g: g["saving"]["mean"]) if ok else None


def group(ev: dict, config: str | None) -> dict | None:
    """A configuration's grouped measures, by name; None when it has no results (or config is None)."""
    return next((g for g in ev["groups"] if g["name"] == config), None)


def paired(ev: dict, a: str | None, b: str | None) -> dict | None:
    """The paired test (compare.py) of run a against run b, both named by results file stem (e.g. ..._t0)."""
    return next((p for p in ev["paired"] if p["a"] == a and p["b"] == b), None)


def cascade_rows(ev: dict) -> dict:
    """The cascade replay's rows with the guardrail on (the deployable setting), by configuration."""
    return {r["config"]: r for r in (ev["cascade"] or {}).get("rows", []) if r["guard"] == "mismatch"}


def v2_cascade(ev: dict) -> dict | None:
    """The cascade with the data-fixed student (sft-gold-v2) as the first tier: one replay per repeated run
    (cascade_v2_t*.json). Each measure is stats over the runs; guardrail on unless named otherwise."""
    reps = ev.get("cascades_v2") or []
    if not reps:
        return None
    # short name used in the text -> the field of a replay row
    keys = {"automation": "automation", "wrong": "wrong", "escalated": "escalated", "usd": "usd_per_question",
            "saving": "monthly_saving_yen", "large_share": "large_model_share"}

    def tier(config: str, guard: str = "mismatch") -> dict:
        """One configuration's rows from every replay, as stats. all_meet needs at least one row: all() of an
        empty list would be True."""
        rs = [r for c in reps for r in c["rows"] if r["config"] == config and r["guard"] == guard]
        return {k: stats([r.get(v) for r in rs]) for k, v in keys.items()} | \
            {"all_meet": bool(rs) and all(r["meets_target"] for r in rs)}

    # the cascade's measures at the top level, each model alone under student and large, and the cascade's
    # wrong-answer rate with the guardrail off
    return tier("cascade") | {"runs": len(reps), "student": tier("student-only"), "large": tier("large-only"),
                              "wrong_noguard": tier("cascade", "off")["wrong"]}


def cascade_gpu_breakeven(ev: dict, a: dict, vc: dict, b: dict) -> float | None:
    """Questions a month from which the cascade's extra automation (analyst time saved) pays for a dedicated GPU for
    the student, at the measured GPU cost of the served student (serving benchmark)."""
    # A dedicated GPU's monthly cost, from the first serving benchmark of a model other than the recommended one.
    # It is GPU $/hour x GPUs x 730 hours: it depends on the GPU price, not on the model served.
    gpu = next((s["summary"].get("dedicated_gpu_usd_per_month") for s in ev["serving"]
                if s["preset"] != preset_of(b["name"]) and s["summary"].get("dedicated_gpu_usd_per_month")), None)
    gain = vc["automation"]["mean"] - b["automation"]["mean"]  # extra share of questions answered safely
    if not gpu or gain <= 0:
        return None
    # GPU yen a month / analyst yen saved per question (gain x analyst minutes per question / 60 x yen per hour)
    return gpu * a["yen_per_usd"] / (gain * a["analyst_minutes_per_question"] / 60 * a["analyst_yen_per_hour"])


def roles(ev: dict) -> dict:
    """Which results stand for the student, its base model, its rank-8 variant and the large model (from the
    cascade replay's inputs and the preset naming)."""
    if not ev["cascade"]:
        return {}
    # Results file stems, as the paired tests name them. With student vllm-qwen3-4b-sft-n3_t0: base
    # vllm-qwen3-4b-n3_t0, r8 vllm-qwen3-4b-sft-r8-n3_t0; large vllm-gpt-oss-120b-glossary-n3_t0 without the glossary
    # is vllm-gpt-oss-120b-n3_t0.
    s, l = Path(ev["cascade"]["student"]).stem, Path(ev["cascade"]["large"]).stem
    return {"student": s, "base": s.replace("-sft", ""), "r8": s.replace("-sft", "-sft-r8"), "large": l,
            "large_noglossary": l.replace("-glossary", "")}


# ---------- findings text (the sections of results/report.md only) ----------

def findings(ev: dict, a: dict) -> dict[str, str]:
    """The report's text, by key: bottom (the bottom line), bench, guard, cascade, training, failures, mined, serving
    and prod; the tables bench_table, cascade_table and serving_table; and v3 and gate, which are dicts of parts
    (intro, table, results). Most sections whose inputs are missing say which script to run instead."""
    t = {}
    b = best_group(ev)  # the recommended single configuration, or None
    ro = roles(ev)
    rows = cascade_rows(ev)  # the first student's cascade replay, guardrail on
    stu = group(ev, config_of(ro["student"])) if ro else None  # that student's own runs
    serving = {s["preset"]: s for s in ev["serving"]}

    # Bottom line
    # The cascade when it meets the limit and saves more than the best single configuration; else that configuration
    # (with the next step or why the student doesn't pay, and its serving cost); else why nothing is recommended.
    casc, large = rows.get("cascade"), rows.get("large-only")
    if casc and casc["meets_target"] and (not b or casc["monthly_saving_yen"] > b["saving"]["mean"]):
        t["bottom"] = (f"Recommendation: deploy the cascade (student first, the large model for what it declines, then an "
                       f"analyst) with the 年度 guardrail. It answers {pct(casc['automation'])} of questions automatically "
                       f"and correctly, sends {pct(casc['escalated'])} to an analyst and lets {pct(casc['wrong'])} through "
                       f"wrong (limit {pct(a['max_wrong_rate'])}). Estimated saving {yen(casc['monthly_saving_yen'])} a "
                       "month after AI cost, on the assumptions below.")
    elif b:
        runs = f"in {b['trials']} repeated runs" if b["trials"] > 1 else "in one run"
        t["bottom"] = (f"Recommendation: deploy {b['label']} with the 年度 guardrail. On {b['n']} held-out questions, "
                       f"{runs}, it answered {rng(b['automation'])} automatically and correctly, sent "
                       f"{rng(b['escalated'])} to an analyst and let {rng(b['wrong'])} through wrong (limit "
                       f"{pct(a['max_wrong_rate'])}). AI cost is {usd(mean(b['usd']))} a question at W&B Inference prices; the "
                       f"estimated saving is "
                       f"{yen(b['saving']['mean'])} a month, on the assumptions below.")
        vc = v2_cascade(ev)
        nxt = ""
        # the next step: the v2 student's cascade, when it met the limit in every replay and saves more than b
        if vc and vc["all_meet"] and vc["saving"]["mean"] > b["saving"]["mean"]:
            be = cascade_gpu_breakeven(ev, a, vc, b)  # questions a month; the text rounds it to the nearest hundred
            nxt = (f" Next: put the fine-tuned 4B student, after its training-data fix, in front of it. Replayed on the "
                   f"same {vc['runs']} runs, that cascade answered {rng(vc['automation'])} automatically with "
                   f"{rng(vc['wrong'])} wrong, and the saving rises to {yen(vc['saving']['mean'])} a month. It needs the "
                   "student served per token, as a W&B Inference LoRA would be (the self-hosted student here stands in "
                   "for one)" + (f"; on a dedicated GPU it pays from about {round(be, -2):,.0f} questions a month" if be
                                 else "") + ".")
        # otherwise, when the first student's cascade saves no more than the large model alone: why it doesn't pay
        elif stu and casc and large and casc["monthly_saving_yen"] <= large["monthly_saving_yen"]:
            t["bottom"] += (f" A fine-tuned 4B model was tested as a first tier in front of the large model and doesn't "
                            f"pay here: it answers only {rng(stu['automation'])} safely, and asking it first costs "
                            f"{usd(casc['usd_per_question'])} a question against {usd(large['usd_per_question'])} for the "
                            "large model alone, for the same automation.")
        # the recommended model's serving benchmark, if it has one: the customer's monthly tokens and cost
        s = serving.get(preset_of(b["name"]), {}).get("summary", {})
        if s.get("customer_monthly_usd_serverless") is not None:
            t["bottom"] += (f" At {a['questions_per_month']:,} questions a month it uses about "
                            f"{big(s['customer_monthly_tokens'])} tokens: ${s['customer_monthly_usd_serverless']:,.2f} a "
                            f"month on serverless inference, against ${s['dedicated_gpu_usd_per_month']:,.0f} a month for "
                            "a dedicated GPU.")
        t["bottom"] += nxt
    elif ev["configs"]:
        t["bottom"] = (f"No configuration met the {pct(a['max_wrong_rate'])} wrong-answer limit yet. The table below "
                       "shows how close each one came; the next step is in 'What we'd do next'.")
    else:
        t["bottom"] = "No evaluations found in results/. Run scripts/run_eval.py first."

    # 2. Benchmark runs
    if ev["groups"]:
        # sorted by mean monthly saving, the measure the recommendation uses, not by accuracy
        rows_md = ["| Configuration | Runs | Accuracy | Safe automation | Wrong | Escalated | $/question | Monthly saving |",
                   "|---|---|---|---|---|---|---|---|"]
        for g in sorted(ev["groups"], key=lambda g: -g["saving"]["mean"]):
            rows_md.append(f"| {g['label']} | {g['trials']} | {rng(g['accuracy'])} | {rng(g['automation'])} "
                           f"| {rng(g['wrong'])} | {rng(g['escalated'])} | {rng(g['usd'], usd)} "
                           f"| {rng(g['saving'], yen)} |")
        t["bench_table"] = "\n".join(rows_md)
        n = ev["groups"][0]["n"]
        t["bench"] = (f"Each configuration answered the same {n} held-out factory questions, sampling 3 answers per "
                      "question; their agreement is the confidence. Most evaluations were repeated 3 times: the table "
                      "shows the mean and, in brackets, the range over the repeats. For each run the confidence "
                      "threshold is the one with the most automation that keeps wrong answers under "
                      f"{pct(a['max_wrong_rate'])}. Accuracy alone would pick a different winner: what the customer buys "
                      "is safe automation at a bounded error rate. W&B runs are named eval-vllm-<model>[-glossary]-n3-t<repeat>.")
        # the glossary's effect: the large model without vs with it, paired on the first run of each
        gl = paired(ev, ro.get("large_noglossary"), ro.get("large")) if ro else None
        if gl:
            by = gl["by_category"]
            worst = gained(by)  # the categories where the glossary won the most questions back
            t["bench"] += (f" The glossary (six lines of business-calendar rules in the system prompt) is the biggest "
                           f"lever: it raised {label(config_of(gl['a']))}'s accuracy from {pct(gl['acc_a'])} to "
                           f"{pct(gl['acc_b'])} (first run of each; +{gl['diff_b_minus_a'] * 100:.1f} points, 95% CI "
                           f"{gl['bootstrap_ci'][0] * 100:.1f} to {gl['bootstrap_ci'][1] * 100:.1f}, McNemar p = "
                           f"{gl['mcnemar_p']:.1g}), mostly on "
                           + " and ".join(f"{cat(k)} questions ({pct(by[k]['acc_a'])} → {pct(by[k]['acc_b'])})"
                                          for k in worst)
                           + ".")
    else:
        t["bench"], t["bench_table"] = "Not run yet: scripts/run_eval.py.", ""

    # 3. Guardrail
    # counted over the runs (not configurations) that meet the limit, each at its own chosen threshold
    deploy = [c for c in ev["configs"] if c["chosen"]["meets_target"]]
    if deploy:
        tot = Counter()
        for c in deploy:
            tot.update({k: c["guard"][k] for k in ("blocked", "prevented", "false_alarms", "missed")})
        t["guard"] = (f"On the runs that meet the wrong-answer limit, the guardrail blocked {tot['blocked']} answers that "
                      f"all 3 samples agreed on: {tot['prevented']} were wrong (a wrong number stopped) and "
                      f"{tot['false_alarms']} were right (false alarms).")
        if tot["missed"]:
            one = tot["missed"] == 1
            t["guard"] += (f" {tot['missed']} confident wrong answer{'' if one else 's'} had another cause (such as a "
                           f"wrong filter) and {'was' if one else 'were'} not the guardrail's to catch.")
        # the configuration whose safe automation the guardrail raises most (mean with it minus mean without it)
        helped = max(ev["groups"], key=lambda g: mean(g["automation"]) - (mean(g["noguard_automation"]) or 0.0))
        gain = mean(helped["automation"]) - (mean(helped["noguard_automation"]) or 0.0)
        if gain > 0.05:  # worth a sentence only above 5 points of extra safe automation
            before = ("can't meet the limit on confidence alone (it would have to escalate everything)"
                      if not helped["noguard_meets_target"] else
                      f"answers {rng(helped['noguard_automation'])} automatically on confidence alone")
            t["guard"] += (f" It matters most where the model misreads the calendar: {helped['label']} {before}; "
                           f"with the guardrail it answers {rng(helped['automation'])} automatically with "
                           f"{rng(helped['wrong'])} wrong.")
        if b and b["guard"]["blocked"] == 0:
            t["guard"] += (f" On {b['label']} it blocked nothing: that configuration made no date errors the guardrail "
                           "could see, and the guardrail stays on as a safety net.")
    elif ev["configs"]:
        t["guard"] = "No run met the wrong-answer limit, so the guardrail never sent an answer out."
    else:
        t["guard"] = "Not run yet: scripts/run_eval.py."

    # 4. Cascade
    if rows:
        s, l, c = rows.get("student-only"), rows.get("large-only"), rows.get("cascade")
        vc = v2_cascade(ev)
        # with the v2 replays in the same table, the first student's rows say v1 to tell the two apart
        names = ({"student-only": "student v1 alone", "large-only": "large model alone", "cascade": "cascade, student v1"}
                 if vc else {"student-only": "student alone", "large-only": "large model alone", "cascade": "cascade"})
        md = ["| Configuration | Safe automation | Wrong | Escalated | $/question | Monthly saving | Answered by the large model |",
              "|---|---|---|---|---|---|---|"]
        for r in (s, l, c):
            if r:
                md.append(f"| {names.get(r['config'], r['config'])} | {pct(r['automation'])} | {pct(r['wrong'])} "
                          f"| {pct(r['escalated'])} | {usd(r['usd_per_question'])} | {yen(r['monthly_saving_yen'])} "
                          f"| {pct(r['large_model_share'])} |")
        if vc:
            for name, d in ((f"student v2 alone ({vc['runs']} runs)", vc["student"]),
                            (f"cascade, student v2 ({vc['runs']} runs)", vc)):
                md.append(f"| {name} | {rng(d['automation'])} | {rng(d['wrong'])} | {rng(d['escalated'])} "
                          f"| {usd(d['usd']['mean'])} | {yen(d['saving']['mean'])} | {rng(d['large_share'])} |")
        t["cascade_table"] = "\n".join(md)
        t["cascade"] = ("The cascade asks the student first, sends the questions it declines to the large model, and then "
                        "to an analyst, with the guardrail on. It is replayed from the student's and the large model's "
                        "evaluations, so it costs nothing extra to measure.")
        if s and l and c:
            first = "With the first student (v1), the student" if vc else "The student"
            t["cascade"] += (f" {first} answered {pct(s['automation'])} of the questions itself, the large model "
                             f"{pct(c['large_model_share'])}, an analyst {pct(c['escalated'])}.")
            if c["monthly_saving_yen"] <= l["monthly_saving_yen"]:
                # cheaper: the large model costs less per question than the student itself (a missing cost counts as 0)
                cheaper = (s["usd_per_question"] or 0) > (l["usd_per_question"] or 0)
                t["cascade"] += (f" It doesn't pay here: automation is the same as the large model alone "
                                 f"({pct(l['automation'])}), but every question pays for a student call first, so it "
                                 f"costs {usd(c['usd_per_question'])} a question against {usd(l['usd_per_question'])}."
                                 + (f" At these prices the large model is even the cheaper of the two per question "
                                    f"({usd(l['usd_per_question'])} vs {usd(s['usd_per_question'])} for the student)."
                                    if cheaper else "")
                                 + " A student first tier pays only when it is much cheaper per question than the "
                                   "large model and good enough to take most of the traffic.")
            else:
                t["cascade"] += (f" It pays: the same safety at {usd(c['usd_per_question'])} a question against "
                                 f"{usd(l['usd_per_question'])} for the large model alone.")
        if vc:
            # beats: the cascade automates more than either model alone, so the two models miss different questions
            beats = (vc["automation"]["mean"] > vc["large"]["automation"]["mean"]
                     and vc["automation"]["mean"] > vc["student"]["automation"]["mean"])
            t["cascade"] += (f" With the student after its training-data fix (sft-gold-v2, section 5) as the first tier, "
                             f"replayed on each of the {vc['runs']} repeated runs, the cascade answered "
                             f"{rng(vc['automation'])} automatically with {rng(vc['wrong'])} wrong, against "
                             f"{rng(vc['large']['automation'])} for the large model alone and "
                             f"{rng(vc['student']['automation'])} for the student alone"
                             + (": the two models miss different questions." if beats else ".")
                             + f" The large model took {rng(vc['large_share'])} of the questions and an analyst "
                             f"{rng(vc['escalated'])}. Without the guardrail the same cascade lets "
                             f"{rng(vc['wrong_noguard'])} through wrong. With the student priced per token it costs "
                             f"{usd(vc['usd']['mean'])} a question and saves {yen(vc['saving']['mean'])} a month, against "
                             f"{yen(vc['large']['saving']['mean'])} for the large model alone.")
    else:
        t["cascade"], t["cascade_table"] = "Not run yet: scripts/cascade_report.py.", ""

    # 5. Fine-tuning the student
    t["training"] = training_text(ev, ro)
    t["v3"] = v3_text(ev)  # section 6: the real-data students
    t["gate"] = gate_text(ev)  # section 7: the agreement gate
    # gate_text's sentence for the bottom line, when it writes one, ends the bottom line
    if t.get("bottom") and t["gate"]["bottom"]:
        t["bottom"] += t["gate"]["bottom"]
    t["failures"] = failure_text(ev, ro)
    if ev["mined"]:
        t["mined"] = (f"{ev['mined']['failures']} simulated production turns failed or escalated "
                      f"({counts(ev['mined']['by_type'])}). Their gold SQL, standing in for an analyst's correction, was added to "
                      "a new version of the training data (sft-gold-plus-mined), ready for the next training run "
                      "(lineage below).")
    else:
        t["mined"] = "Failure mining not run yet: scripts/simulate_traffic.py, then scripts/mine_failures.py."

    # 8. Serving cost
    t["serving"], t["serving_table"] = serving_text(ev, a, b)

    # 9. Production monitoring
    if ev["traffic"]:
        tr = ev["traffic"]
        reasons = {k: v for k, v in tr["reasons"].items() if k != "answered"}  # escalation reasons only
        ti = tr["tiers"]
        # "all <reason>" when every escalation had the same reason, else "3 <reason>, 2 <reason>"
        why = (f"all {next(iter(reasons)).replace('_', ' ')}" if len(reasons) == 1 else counts(reasons))
        t["prod"] = (f"{tr['turns']} simulated production turns through the cascade: the student answered "
                     f"{ti.get('student', 0)}, the large model {ti.get('large', 0)}, and {ti.get('analyst', 0)} went to "
                     f"an analyst ({why}).")
        un = tr["unanswerable"]
        if un:
            # "Both" or "All <n>" when every unanswerable question was escalated, else "<k> of the <n>"
            who = (("Both" if len(un) == 2 else f"All {len(un)}") if all(un) else f"{sum(un)} of the {len(un)}")
            t["prod"] += (f" {who} deliberately unanswerable questions (data the database doesn't hold) "
                          f"{'was' if sum(un) == 1 else 'were'} escalated to an analyst"
                          + ("." if all(un) else "; the others got an answer, so the monitor needs another rule."))
    else:
        t["prod"] = "Not run yet: scripts/simulate_traffic.py."
    # the LLM judge's precision and recall, on the first configuration whose runs used the judge
    judged = [g for g in ev["groups"] if g["judge"]]
    if judged:
        j = judged[0]
        t["prod"] += (f" The LLM judge behind the likely-wrong tag was checked against execution accuracy on "
                      f"{j['label']}'s evaluation ({j['judge']['runs']} runs of {j['n']} answers): precision "
                      f"{rng(j['judge']['precision'], lambda x: f'{x:.2f}')}, recall "
                      f"{rng(j['judge']['recall'], lambda x: f'{x:.2f}')}. Precision is how often a flagged answer "
                      "is really wrong, so it sets how much analyst time the tag costs; recall is the share of wrong "
                      "answers it catches. Most of this model's wrong answers have no result at all, which is easy to "
                      "spot: expect lower numbers on subtler mistakes.")
    return t


def training_text(ev: dict, ro: dict) -> str:
    """The fine-tuning section's text on the first 4B student: its LoRA training runs (read from W&B, so left out
    with --offline), then paired tests on the factory questions: rank 8 against the chosen adapter, the base model
    against the fine-tune, and the base model with the glossary instead of training."""
    runs = ev["training"]
    out = []
    if runs:
        r0 = runs[0]
        ranks = sorted({r["lora_r"] for r in runs})
        # the rank comparison uses the runs with gradient checkpointing; the runs without it are the speed test
        by_rank = {k: [r for r in runs if r["lora_r"] == k and r["grad_ckpt"]] for k in ranks}
        seeds = {k: {r["seed"]: r["best_loss"] for r in v} for k, v in by_rank.items()}  # rank -> {seed: best loss}
        nockpt = [r for r in runs if not r["grad_ckpt"]]
        out.append(f"The student is {r0['model']} with a LoRA adapter, trained with Hugging Face Transformers and PEFT on "
                   f"one {r0['gpu']} from the versioned dataset Artifact sft-gold ({r0['examples']} training and "
                   f"{r0['val_examples']} validation examples on a logistics database; the factory test set uses a "
                   f"different schema). {len(runs)} runs: LoRA rank "
                   + " and ".join(f"{k} ({len(v)} seeds)" for k, v in by_rank.items())
                   + (f", plus rank {nockpt[0]['lora_r']} without gradient checkpointing ({len(nockpt)} seeds, a speed "
                      "test)" if nockpt else "")
                   + ". Each run logs training and validation loss, tokens per second, MFU and GPU memory, and saves "
                     "the adapter with the lowest validation loss as a model Artifact.")
        if len(ranks) == 2:
            lo, hi = ranks
            # seed by seed, on the seeds both ranks ran: "in every seed" only when the higher rank always wins
            common = sorted(set(seeds[lo]) & set(seeds[hi]))
            every = common and all(seeds[hi][s] < seeds[lo][s] for s in common)
            fmt = lambda v: f"{min(v):.5f}–{max(v):.5f}"  # noqa: E731
            out.append(f"Rank {hi} reached a lower validation loss than rank {lo} "
                       f"{'in every seed' if every else 'on average'} ({fmt(seeds[hi].values())} vs "
                       f"{fmt(seeds[lo].values())}).")
        if nockpt:
            # the same rank with checkpointing on, for a like-for-like speed comparison
            ck = [r for r in by_rank.get(nockpt[0]["lora_r"], []) if r["tokens_per_s"]]
            if ck and nockpt[0]["tokens_per_s"]:
                # speed-up: mean tokens/s without checkpointing over mean tokens/s with it
                sp = sum(r["tokens_per_s"] for r in nockpt) / len(nockpt) / (sum(r["tokens_per_s"] for r in ck) / len(ck))
                mem = [r["max_mem_gib"] for r in nockpt if r["max_mem_gib"]]
                out.append(f"Turning gradient checkpointing off trained {sp:.1f}x as fast"
                           + (f" at {max(mem):.0f} GiB peak memory" if mem else "") + ".")
                # tensor-core activity (DCGM) and MFU, with and without checkpointing: the sentence needs all four
                t_ck = [r["tensor"] for r in ck if r.get("tensor") is not None]
                t_no = [r["tensor"] for r in nockpt if r.get("tensor") is not None]
                m_ck = [r["mfu"] for r in ck if r.get("mfu")]
                m_no = [r["mfu"] for r in nockpt if r.get("mfu")]
                if t_ck and t_no and m_ck and m_no:
                    out.append(f"The GPU was no busier: NVIDIA DCGM counters from the GPU host's monitoring (copied to W&B "
                               f"by selfhosted/export_gpu_telemetry.py) show the tensor cores active {sum(t_no) / len(t_no):.0f}% of the "
                               f"time without checkpointing and {sum(t_ck) / len(t_ck):.0f}% with it. The gain is the "
                               f"recomputation it no longer does: MFU {pct(sum(m_ck) / len(m_ck))} → "
                               f"{pct(sum(m_no) / len(m_no))}.")
    # rank 8 against the chosen adapter (the cascade's student), paired on their first runs
    pr = paired(ev, ro.get("r8"), ro.get("student")) if ro else None
    if pr:
        chosen = min(runs, key=lambda r: r["best_loss"]) if runs else None  # the run with the lowest validation loss
        out.append(f"On the factory questions the two ranks score the same: {pct(pr['acc_a'])} for rank 8 and "
                   f"{pct(pr['acc_b'])} for the chosen adapter"
                   + (f", rank {chosen['lora_r']} with the lowest validation loss" if chosen else "") + " (difference "
                   f"{pr['diff_b_minus_a'] * 100:+.1f} points, 95% CI {pr['bootstrap_ci'][0] * 100:.1f} to "
                   f"{pr['bootstrap_ci'][1] * 100:.1f}, McNemar p = {pr['mcnemar_p']:.2g}). Validation loss on the "
                   "training schema didn't predict accuracy on a new schema, so the next round picks checkpoints on "
                   "task accuracy.")
    # the base model against the fine-tune: what training changed, category by category
    base = paired(ev, ro.get("base"), ro.get("student")) if ro else None
    if base:
        by = base["by_category"]
        up = gained(by)
        lost = [k for k in by if by[k]["acc_b"] < by[k]["acc_a"] - 0.2]  # categories that lost more than 20 points
        large = group(ev, config_of(ro["large"]))
        out.append(f"Against its base model the fine-tune is better: {pct(base['acc_a'])} → {pct(base['acc_b'])} "
                   f"(+{base['diff_b_minus_a'] * 100:.1f} points, 95% CI {base['bootstrap_ci'][0] * 100:.1f} to "
                   f"{base['bootstrap_ci'][1] * 100:.1f}, McNemar p = {base['mcnemar_p']:.2g}). It learned the calendar: "
                   + ", ".join(f"{cat(k)} {pct(by[k]['acc_a'])} → {pct(by[k]['acc_b'])}" for k in up)
                   + (", but it got worse on " + ", ".join(f"{cat(k)} ({pct(by[k]['acc_a'])} → "
                                                          f"{pct(by[k]['acc_b'])})" for k in lost)
                      + ", through the failed queries described below" if lost else "")
                   + (f". It is still far below the large model's {rng(large['accuracy'])}." if large else "."))
        # the glossary-only baseline: the base model's configuration with -glossary before -n<k>
        stu, gloss = group(ev, config_of(ro["student"])), group(ev, re.sub(r"(-n\d+)$", r"-glossary\1",
                                                                            config_of(ro["base"])))
        # within 3 points of mean accuracy counts as "about the same"
        if stu and gloss and abs(mean(gloss["accuracy"]) - mean(stu["accuracy"])) < 0.03:
            out.append(f"Adding the glossary to the base model, with no training, reaches about the same accuracy: "
                       f"{pct(mean(gloss['accuracy']))} against {pct(mean(stu['accuracy']))} (means over the repeated "
                       f"runs). It doesn't reach the same safety. The fine-tune fails loudly, with a failed query instead "
                       f"of a wrong number, so everything it answers can go out: {pct(mean(stu['automation']))} safe "
                       f"automation, while the base model's confident wrong answers keep it at "
                       f"{pct(mean(gloss['automation']))}.")
    return " ".join(out) if out else "Not run yet: selfhosted/train_sft_local.py (or scripts/train_sft_serverless.py)."


def v3_text(ev: dict) -> dict[str, str]:
    """The v3 section: what changed, accuracy (strict and lenient) and business tables, paired and cascade results."""
    e3 = ev.get("v3")
    if not e3:
        return {"intro": "Running: selfhosted/pipeline_v3.sh, then selfhosted/analyze_v3.sh.", "table": "", "results": ""}
    g, mix = e3["groups"], e3["mix"] or {}
    lg = e3.get("lenient_groups") or {}
    lp = e3.get("lenient_paired") or []
    tr = e3.get("training") or {}  # the training run's numbers (read from W&B, so empty with --offline)
    # configuration names; big shadows the big() formatter inside this function
    student, base, big = V3_STUDENT, V3_ROWS[0][0], V3_LARGE
    intro = ("v1 and v2 learned from our own generator: 166 questions on one logistics database. v3 keeps the model "
             "and the settings (Qwen3-4B, LoRA rank 8, batch 4, no gradient checkpointing) and changes the data to "
             f"public text-to-SQL benchmarks: {mix.get('spider/kept', 0):,} Spider questions with MultiSpider's human "
             f"Japanese, {mix.get('bird/kept', 0):,} BIRD questions in our Japanese translation (BIRD-SQL-Japanese on "
             "Hugging Face) and the 166 fiscal-calendar examples five times over")
    if tr.get("train_conversations"):
        intro += (f": {tr['train_conversations']:,} conversations after dropping questions whose gold SQL fails or "
                  f"returns nothing and the {tr.get('dropped_long_examples', 0)} longest, one epoch")
    intro += (", with the glossary in every system prompt. It is tested on databases it never saw: two manufacturing "
              "databases held out of BIRD (a bicycle maker and a beer factory), Spider dev (human Japanese) and BIRD "
              "dev (translated), plus the factory calendar test. Strict execution accuracy, the benchmarks' own "
              "measure, counts an answer with extra columns as wrong (the year and its count, when the question asks "
              "for the year). A reader gets the answer either way, and a model fine-tuned on these benchmarks learns "
              "their answer format, so each cell also shows lenient accuracy: the answer's result contains the gold "
              "result exactly (scripts/rescore_lenient.py). Section 7 turns these into business numbers.")

    def size(split: str) -> str:
        """A column header's suffix: the test set's question count, times its runs when it was repeated."""
        x = next((v for (n, s_), v in g.items() if s_ == split), None)
        return "" if not x else f" ({x['n']:,}" + (f" × {x['trials']}" if x["trials"] > 1 else "") + ")"

    def acc_cell(model: str, split: str) -> str:
        """Mean strict accuracy, then mean lenient accuracy when it was re-scored; '–' when the model has no results
        on that test set."""
        x, y = g.get((v3_config(model, split), split)), lg.get((v3_config(model, split), split))
        if not x:
            return "–"
        return f"{pct(mean(x['accuracy']))}" + (f" / {pct(mean(y['accuracy']))}" if y else "")

    heads = " | ".join(V3_SPLITS[s_] + size(s_) for s_ in V3_SPLITS)
    acc = [f"| Accuracy: strict / lenient | {heads} |", "|---|" + "---|" * len(V3_SPLITS)]
    acc += [f"| {lab} | " + " | ".join(acc_cell(m, s_) for s_ in V3_SPLITS) + " |" for m, lab in V3_ROWS]

    def pair(a_model: str, split: str, pool: list) -> dict | None:
        """The paired test of a_model against the v3 student on one test set, first runs (_t0), from pool."""
        a_name, b_name = f"{v3_config(a_model, split)}_t0", f"{v3_config(student, split)}_t0"
        return next((p_ for p_ in pool if p_["a"] == a_name and p_["b"] == b_name), None)

    out = []
    # One sentence per test set: v3 against its base model and against gpt-oss-120b, on the lenient paired tests when
    # results/lenient/ has them, else on the strict ones. A test set without either pair is skipped.
    for split in SPLITS:
        pb, pg = pair(base, split, lp or ev["paired"]), pair(big, split, lp or ev["paired"])
        if not (pb or pg):
            continue
        line = f"{V3_SPLITS[split]} ({'lenient' if lp else 'strict'}):"
        if pb:
            line += (f" v3 {pct(pb['acc_b'])} against {pct(pb['acc_a'])} before fine-tuning "
                     f"({pb['diff_b_minus_a'] * 100:+.1f} points, McNemar p = {pb['mcnemar_p']:.2g})")
        if pg:
            line += (f"; gpt-oss-120b {pct(pg['acc_a'])} ({pg['diff_b_minus_a'] * 100:+.1f} points for v3, 95% CI "
                     f"{pg['bootstrap_ci'][0] * 100:+.1f} to {pg['bootstrap_ci'][1] * 100:+.1f}, p = "
                     f"{pg['mcnemar_p']:.2g}; v3 alone right on {pg['only_b_right']}, gpt-oss alone on "
                     f"{pg['only_a_right']})")
        out.append(line + ".")
    # the factory test: v3 against v2 and gpt-oss-120b, means over the repeated runs
    fv3, fv2, fbig = (g.get((m, "factory_eval")) for m in (student, V3_ROWS[1][0], big))
    fv31 = g.get((V31_STUDENT, "factory_eval"))
    if fv3 and fv2:
        out.append(f"Factory calendar: v3 {pct(mean(fv3['accuracy']))} over {fv3['trials']} runs against v2's "
                   f"{pct(mean(fv2['accuracy']))}" + (f" and gpt-oss-120b's {pct(mean(fbig['accuracy']))}" if fbig else "")
                   + " (lenient scoring changes nothing here).")
    if fv31:
        # v3.1, the targeted fix: v3 against v3.1 on the factory probe (a paired test per run, and each student's
        # probe accuracy), then v3.1's cascade replays (alone: the student by itself; cas: the student-first cascade)
        probe = [p_ for p_ in ev["paired"] if p_["a"].startswith(f"{student}-factory_probe_t")
                 and p_["b"].startswith(f"{V31_STUDENT}-factory_probe_t")]
        pv3, pv31 = g.get((f"{student}-factory_probe", "factory_probe")), g.get((f"{V31_STUDENT}-factory_probe", "factory_probe"))
        casc = [json.loads(f.read_text()) for f in sorted(RESULTS.glob("cascade_v31_t*.json"))]
        alone = [r for c in casc for r in c["rows"] if r["config"] == "student-only" and r["guard"] == "mismatch"]
        cas = [r for c in casc for r in c["rows"] if r["config"] == "cascade" and r["guard"] == "mismatch"]
        line = ("v3.1 targets v3's one repeated factory mistake: for 「YYYY年の不良数の合計はいくつですか？」 it summed "
                "downtime minutes (停止分) instead of defects (不良数). The fix is taught on the logistics training database "
                "only (42 bare-total questions, each phrasing used for every measure, half of them reading the table "
                "without the measure first; x5 in the mix), never on the factory test database.")
        if pv3 and pv31:
            line += (f" On a probe of 27 new factory questions in phrasings used nowhere else, accuracy rose from "
                     f"{pct(mean(pv3['accuracy']))} to {pct(mean(pv31['accuracy']))} (mean of 3 runs"
                     + (f"; per-run McNemar p = {', '.join(f'{x:.2g}' for x in sorted(p_['mcnemar_p'] for p_ in probe))}" if probe else "")
                     + ").")
        if alone:
            ok = [r for r in alone if r["meets_target"]]
            line += (f" Alone, v3.1 stays within the limit in {len(ok)} of {len(alone)} factory runs"
                     + (f" ({', '.join(pct(r['automation']) for r in ok)} automated, 0 wrong)" if ok else "")
                     + "; in the other it still repeats the two mistakes.")
        if cas:
            okc = [r for r in cas if r["meets_target"]]
            line += (f" The student-first cascade (v3.1, then gpt-oss-120b) answers "
                     f"{', '.join(pct(r['automation']) for r in okc)} automatically with 0 wrong in {len(okc)} of "
                     f"{len(cas)} runs. The real-database tests don't change (lenient paired tests, all p > 0.4), so the "
                     "fix cost nothing elsewhere, but it isn't reliable alone: the agreement gate (section 7) stays the "
                     "safety net.")
        out.append(line)
    return {"intro": intro, "table": "\n".join(acc), "results": " ".join(out)}


# gate_report.py's rule names -> the gate table's row labels, in the table's row order
GATE_LABELS = {"large-only": "gpt-oss-120b alone (its own samples agree)",
               "student-only": "The student alone (its own samples agree)",
               "cascade": "Cascade: the student, then gpt-oss-120b",
               "agree": "Both models return the same rows",
               "agree, both unanimous": "Same rows, and each model's samples all agree",
               "agree, else large": "Same rows, else gpt-oss-120b alone when sure",
               "agree (unanimous), else large": "Same rows and unanimous, else gpt-oss-120b when sure"}


def gate_text(ev: dict) -> dict[str, str]:
    """Section 7: one model agreeing with itself vs two models agreeing (gate_report.py)."""
    gr = ev.get("gate")
    if not gr:
        return {"intro": "Not run yet: scripts/gate_report.py (in selfhosted/analyze_v3.sh).", "table": "", "results": "",
                "bottom": ""}
    # summ: rule -> test set -> automation, wrong, all_meet (within the limit in every run) and runs
    summ, sets = gr["summary"], list(V3_SPLITS)
    sets = [x for x in sets if any(x in summ[p] for p in summ)]  # the test sets the replay covered, in table order
    lim = gr["max_wrong_rate"]
    intro = ("Today an answer goes out when the model's own three samples agree and the 年度 guardrail passes. That "
             "is not enough evidence on databases the models don't know: at the wrong-answer limit neither the "
             "student nor gpt-oss-120b automates anything on the manufacturing, Spider or BIRD tests, because three "
             "samples that agree are still wrong too often. On the factory test the student can repeat a confident "
             "mistake that the guardrail can't see (it sums downtime minutes for 不良数, defects: v3 in every run, "
             "v3.1 in one of three). A second opinion from a different model is stronger evidence, because the two "
             "models' mistakes differ. Every rule below is replayed from the evaluations above, with no new model "
             "calls, with student " + gr.get("student_label", "v3") + "; agreement means the two final queries "
             "return the same rows. Both models answer every question, which adds the student's cost (about $0.002 a "
             "question). The guardrail here is the corrected one (2026-12-09): it reads each date bound's operator and "
             "checks only a single period named in the question's own words, which removed its 94 false alarms on the "
             "Spider and BIRD sets.")
    head = "| Safe automation · wrong | " + " | ".join(V3_SPLITS[x] for x in sets) + " |"
    md = [head, "|---|" + "---|" * len(sets)]
    # one row per rule the replay has; label shadows the label() function inside this function
    for pol, label in GATE_LABELS.items():
        if pol not in summ:
            continue
        cells = []
        for x in sets:
            m = summ[pol].get(x)
            if not m:
                cells.append("–")  # the rule wasn't replayed on this test set
            elif m["automation"] == 0 and m["wrong"] == 0:
                cells.append("0%")  # nothing qualifies: every question goes to an analyst
            else:
                # automation · wrong, with ✗ when a run is over the limit
                cells.append(f"{pct(m['automation'])} · {pct(m['wrong'])}" + ("" if m["all_meet"] else " ✗"))
        # the rule gate_report.py chose on the development set (--choose-on), then applied unchanged elsewhere
        mark = " (chosen on BIRD dev)" if pol == gr.get("chosen") else ""
        md.append(f"| {label}{mark} | " + " | ".join(cells) + " |")
    md.append(f"\n0%: nothing qualifies within the {pct(lim)} wrong-answer limit, so every question goes to an analyst. "
              f"✗: over the limit (factory: in at least one of its runs). Factory: mean of 3 runs; the other sets: "
              "lenient scoring, one run.")
    out = []
    # the factory test: gpt-oss-120b alone against "agree, else large", the factory variant of the gate
    f_large, f_best = summ.get("large-only", {}).get("factory_eval"), summ.get("agree, else large", {}).get("factory_eval")
    if f_large and f_best and f_best["all_meet"]:
        out.append(f"On the factory test, agreement or else gpt-oss-120b alone when sure answers "
                   f"{pct(f_best['automation'])} automatically with {pct(f_best['wrong'])} wrong in every run, against "
                   f"{pct(f_large['automation'])} for gpt-oss-120b alone: the student's agreement adds answers the "
                   "large model wasn't sure of, and its two confident mistakes never go out, because gpt-oss disagrees.")
    casc_f = summ.get("cascade", {}).get("factory_eval")
    # The gate replay's cascade switches the student off in a run where it has no threshold within the limit.
    # fixed: cascade_report.py's replays of the same runs that miss the limit; there that student still answers when
    # unanimous (threshold 1.0), as a cascade deployed with one threshold would.
    if casc_f and f_best and casc_f["automation"] > f_best["automation"]:
        fixed = [r for f in sorted(RESULTS.glob("cascade_v31_t*.json" if gr.get("student_label") == "v3.1"
                                                 else "cascade_v3_t*.json"))
                 for r in json.loads(f.read_text())["rows"]
                 if r["config"] == "cascade" and r["guard"] == "mismatch" and not r["meets_target"]]
        out.append(f"The student-first cascade looks better ({pct(casc_f['automation'])}), but only because the replay "
                   "chooses each tier's threshold per run, on the same questions, and switches the student off in a run "
                   "where its own samples can't stay within the limit."
                   + (f" Deployed with one threshold, that run lets the student's confident mistakes through "
                      f"({pct(fixed[0]['automation'])} automated, {pct(fixed[0]['wrong'])} wrong)." if fixed else "")
                   + " The agreement gate needs no such choice, which is why it's the rule to deploy.")
    # the rule with the most automation within the limit on the development set (choose_on), or None
    ch = gr.get("chosen")
    if ch and summ[ch][gr["choose_on"]]["automation"] == 0:
        out.append("No rule automates anything within the limit on BIRD dev with this student, so there is no rule to "
                   "carry over to the other sets: on unfamiliar real databases, even two models agreeing are wrong too "
                   "often for a 1% limit. A new customer database needs its gate chosen on the customer's own "
                   "questions, and the assistant starts as a draft for the analyst.")
    elif ch:
        tr = summ[ch]
        # the chosen rule on every other test set: the set's short name (before " ("), automation at its wrong rate
        others = [f"{V3_SPLITS[x].split(' (')[0].lower()} {pct(tr[x]['automation'])} at {pct(tr[x]['wrong'])} wrong"
                  for x in sets if x != gr["choose_on"] and x in tr]
        out.append(f"Chosen without looking at the other sets, the best rule within the limit on BIRD dev is "
                   f"'{GATE_LABELS[ch].lower()}': {pct(tr[gr['choose_on']]['automation'])} automated at "
                   f"{pct(tr[gr['choose_on']]['wrong'])} wrong there. Applied unchanged elsewhere: " + "; ".join(others)
                   + ". On unfamiliar real databases even two models agreeing are wrong too often for a 1% limit, and "
                   "the right rule differs by database, so for a new customer database the gate is chosen on a set of "
                   "the customer's own questions, and the assistant starts as a draft for the analyst on the rest.")
    # a sentence for the report's bottom line, only when the factory rule stays within the limit in every run and
    # automates more than gpt-oss-120b alone
    bottom = ""
    if f_large and f_best and f_best["all_meet"] and f_best["automation"] > f_large["automation"]:
        bottom = (f" With the real-data student as a second opinion (answer when both models return the same rows, else "
                  f"gpt-oss-120b alone when sure), {pct(f_best['automation'])} of factory questions go out automatically "
                  f"with {pct(f_best['wrong'])} wrong in all 3 runs; unlike v2, that student also holds up on databases "
                  "it never saw (section 6). On public databases neither model, nor any gate tried, stays within the "
                  "limit everywhere: a new database needs its gate tuned on the customer's own questions first "
                  "(section 7).")
    return {"intro": intro, "table": "\n".join(md), "results": " ".join(out), "bottom": bottom}


def failure_text(ev: dict, ro: dict) -> str:
    """Why the first student fails, from tool_errors.json: answers that end without a working query, the kind of SQL
    error behind them (a column read through the wrong table alias), what its training data taught it (fixed alias
    letters, never a failed query that gets fixed), and the large model's errors for comparison. The data fix
    (fix_text) follows when it has results. Empty without the inputs."""
    te = ev["tool_errors"]
    if not te or not ro:
        return ""
    e = te["evals"].get(eval_name(ro["student"]))  # tool_errors.json is keyed by evaluation name (...-t0)
    gold = te["training"].get("sft_gold.jsonl")  # the check of the student's training data
    if not e or not e.get("run_sql_errors"):
        return ""
    k = e["by_kind"]  # run_sql errors by kind (tool_errors.py classifies them against the schema)
    ended = e.get("ended") or {}  # how the answers ended: without SQL, errors and steps per sample
    # the two alias kinds (undefined_alias, column_on_wrong_table) are the wrong-alias errors; "every one of them"
    # only when they account for all the failed queries
    out = [f"Why it still fails: {ended.get('without_sql', '?')} of its {ended.get('answers', '?')} answers ended "
           f"without a working query. {e['run_sql_errors']} of its {e['run_sql']} queries failed, and "
           + ("every one of them" if (k.get('column_on_wrong_table', 0) + k.get('undefined_alias', 0)) ==
              e['run_sql_errors'] else f"{k.get('column_on_wrong_table', 0) + k.get('undefined_alias', 0)} of them")
           + f" read a column through a wrong table alias, for example `{e['example']['sql']}` "
             f"({e['example']['error'].removeprefix('ERROR: ')})."]
    # consistent: in the training data each alias letter always stands for the same table
    if gold and gold.get("aliases_consistent"):
        letters = ", ".join(f"{a} = {t}" for a, t in gold["alias_tables"].items())
        out.append(f"In the {gold['examples']} examples of sft-gold every alias letter always names the same table "
                   f"({letters}), and the student learned the letters instead of reading the schema: it reuses each "
                   "letter for the kind of table it named in training"
                   + (f" (f for the fact table {gold['alias_tables']['f']}, e for the event records "
                      f"{gold['alias_tables']['e']})" if {"f", "e"} <= set(gold["alias_tables"]) else "")
                   + ", even when its own query gives that letter to another table.")
    if ended.get("tool_errors_per_sample") is not None:
        out.append(f"After a failed query it stops instead of fixing it ({ended['tool_errors_per_sample']:.1f} errors "
                   f"and {ended['steps_per_sample']:.1f} of 10 steps per attempt).")
    # the large model's distillation trajectories, the other training file tool_errors.py checks
    teacher = next((v for n, v in te["training"].items() if n.startswith("sft_distill_")), None)
    if gold:
        out.append(f"It never saw a fix: none of the {gold['examples']} training examples contains a failed query"
                   + (f", and neither do the large model's {teacher['examples']} distillation trajectories"
                      if teacher and not teacher["with_failed_query"] else "") + ".")
    big_model = te["evals"].get(eval_name(ro["large"]))
    if big_model and big_model.get("run_sql"):
        out.append(f"For comparison, the large model ran {big_model['run_sql']} queries with "
                   f"{big_model['run_sql_errors']} errors.")
    fix = fix_text(ev, ro)
    if fix:
        # with the fix in the report, the failure belongs to the first student: the opening is reworded
        out[0] = out[0].replace("Why it still fails:", "Why the first student failed:", 1)
        return " ".join(out) + "\n\n" + fix
    return " ".join(out)


def fix_text(ev: dict, ro: dict) -> str:
    """The data fix (sft-gold-v2): one variable against the rank-8 student, its failure analysis, the glossary."""
    if not ro.get("r8"):
        return ""
    # v2 differs from the rank-8 student only in its data: ...-sft-r8-n3_t0 -> ...-sft-v2-n3_t0
    v2 = ro["r8"].replace("-sft-r8", "-sft-v2")
    v2g = re.sub(r"(-n\d+_t\d+)$", r"-glossary\1", v2)  # the same with the glossary: -glossary before -n<k>_t<k>
    g8, g2, g2g = group(ev, config_of(ro["r8"])), group(ev, config_of(v2)), group(ev, config_of(v2g))
    if not (g8 and g2):
        return ""
    # pr: rank 8 against v2 (the data fix alone); gl: v2 without against with the glossary; d2: what sft-gold-v2 holds
    pr, gl, d2 = paired(ev, ro["r8"], v2), paired(ev, v2, v2g), ev.get("data_v2")
    te = (ev["tool_errors"] or {}).get("evals", {})
    e8, e2 = te.get(eval_name(ro["r8"])), te.get(eval_name(v2))
    out = ["The fix is a new version of the training data, sft-gold-v2, a dataset Artifact with lineage from sft-gold"
           + (f": the same {d2['examples']} questions, with table aliases varied (each rewritten query checked by "
              f"execution to return the same rows) and {d2['with_recovery']} examples in which a failed query is fixed"
              if d2 else "")
           + ". Trained like the rank-8 student (same base model, rank, seed and settings; only the data differs), over "
             f"{g2['trials']} runs each it reaches {rng(g2['accuracy'])} accuracy against {rng(g8['accuracy'])}."
           + (f" Paired on the first run: {pr['diff_b_minus_a'] * 100:+.1f} points, 95% CI "
              f"{pr['bootstrap_ci'][0] * 100:.1f} to {pr['bootstrap_ci'][1] * 100:.1f}, McNemar p = "
              f"{pr['mcnemar_p']:.1g}; {pr['only_b_right']} questions only the new student got right, "
              f"{pr['only_a_right']} only the old one." if pr else "")]
    if e8 and e2:
        out.append(f"Its failed queries fell from {e8['run_sql_errors']} of {e8['run_sql']} to {e2['run_sql_errors']} "
                   f"of {e2['run_sql']}.")
    out.append(f"It answers {rng(g2['automation'])} automatically with {rng(g2['wrong'])} wrong; the guardrail stops "
               "its remaining date-range mistakes (section 3).")
    if pr:
        # questions v2 still gets wrong on the first run, by category: n x (1 - accuracy), most first, zeros dropped;
        # the sentence names the top three
        missed = sorted(((k, round(v["n"] * (1 - v["acc_b"]))) for k, v in pr["by_category"].items()),
                        key=lambda x: -x[1])
        missed = [(k, n) for k, n in missed if n]
        if missed:
            out.append("What it still misses on the first run: " + ", ".join(
                f"{n} {cat(k)} question{'s' if n > 1 else ''} ({pct(pr['by_category'][k]['acc_b'])} right)"
                for k, n in missed[:3]) + ".")
    if gl and g2g and gl["diff_b_minus_a"] < 0:  # only when the glossary lowers v2's accuracy
        cy = gl["by_category"].get("calendar_year")
        out.append(f"The glossary makes it worse: with the glossary in its prompt it scores {rng(g2g['accuracy'])}. "
                   "The student was trained without it, and with it reads calendar years as fiscal years"
                   + (f" ({cat('calendar_year')} questions {pct(cy['acc_a'])} → {pct(cy['acc_b'])})" if cy else "")
                   + ". A student meant to run with the glossary has to be trained with it.")
    return " ".join(out)


def serving_text(ev: dict, a: dict, b: dict | None) -> tuple[str, str]:
    """The serving section's text and table. Per benchmarked model: capacity within the latency SLO, $/1M tokens
    self-hosted and serverless, and the break-even volume. The text gives the method, the recommended model's monthly
    cost, and the volume at which a dedicated GPU would pay; it takes the first benchmark's setup as every one's."""
    if not ev["serving"]:
        return "Not run yet: selfhosted/bench_serving.py.", ""
    st0 = ev["serving"][0]["setup"]
    lv = st0["levels"]  # the concurrency levels tested
    md = ["| Model | Capacity | p95 latency per call | Self-hosted $/1M tokens | Serverless $/1M tokens | "
          "Self-hosting beats serverless (same model) above |", "|---|---|---|---|---|---|"]
    for s in ev["serving"]:
        x = s["summary"]
        if "capacity_total_tokens_per_s" not in x:  # no level stayed within the SLO without errors
            md.append(f"| {s['label']} | none within {x['slo_s']:g} s | - | - | - | - |")
            continue
        # ≥: capacity was reached at the highest level tested, so the server may take more
        cap = (f"{'≥' if x['capacity_is_lower_bound'] else ''}{x['capacity_total_tokens_per_s']:,.0f} tokens/s at "
               f"{x['capacity_concurrency']} concurrent")
        # break-even: "-" without a serverless price; tokens a day (and questions a month) when one GPU can serve that
        # much; otherwise one GPU never beats serverless
        if "breakeven_tokens_per_day" not in x:
            be = "-"
        elif x["breakeven_within_capacity"]:
            be = f"{big(x['breakeven_tokens_per_day'])} tokens/day"
            if x.get("breakeven_questions_per_month"):
                be += f" (~{big(x['breakeven_questions_per_month'])} questions/month)"
        else:
            be = (f"never on one GPU (needs {big(x['breakeven_tokens_per_day'])} tokens/day; it serves "
                  f"{big(x['capacity_tokens_per_day'])})")
        # a benchmark without a serverless price shows $nan in that column
        md.append(f"| {s['label']} | {cap} | {x['capacity_e2e_p95_s']:.1f} s "
                  f"| ${x['selfhosted_usd_per_m_tokens_at_capacity']:.3f} "
                  f"| ${x.get('serverless_usd_per_m_tokens_same_mix', float('nan')):.3f} | {be} |")
    gpu = ev["serving"][0]["summary"]["gpu_usd_per_hour"]
    # the date the GPU price was checked, quoted from the price file's _source note ("... checked 2026-12-09")
    src = json.loads((ROOT / "selfhosted" / "gpu_prices.json").read_text()).get("_source", "")
    checked = re.search(r"checked (\d{4}-\d{2}-\d{2})", src)
    text = (f"Measured on one {st0.get('gpu') or 'GPU'} with vLLM {st0.get('server_version') or ''}, each model alone "
            "on the GPU: agent-shaped requests (system prompt with the glossary, a factory question and a tool-calling "
            f"transcript cut at a random point) at {min(lv)} to {max(lv)} concurrent requests, after a warm-up. "
            f"Capacity is the most throughput whose p95 latency per model call stays under {st0['slo_s']:g} s (an answer "
            f"takes 3 to 5 calls). Self-hosted cost assumes the GPU busy at capacity around the clock, at ${gpu:.2f} per "
            f"GPU-hour (on-demand list price{', checked ' + checked.group(1) if checked else ''}); serverless is the "
            "W&B Inference list price for the same mix of input and output tokens.")
    # the recommended configuration's own benchmark, when its model was benchmarked
    deployed = next((s for s in ev["serving"] if b and preset_of(b["name"]) == s["preset"]), None)
    if deployed and deployed["summary"].get("customer_monthly_tokens"):
        x = deployed["summary"]
        text += (f" This customer's {a['questions_per_month']:,} questions a month are about "
                 f"{big(x['customer_monthly_tokens'])} tokens with {deployed['label']}: "
                 f"${x['customer_monthly_usd_serverless']:,.2f} a month on serverless inference against "
                 f"${x['dedicated_gpu_usd_per_month']:,.0f} a month for a dedicated GPU.")
    vs = student_vs_large(ev, b)
    if vs:
        text += (f" Even a self-hosted {vs['label']}, if it were as accurate, would need about {big(vs['questions'])} "
                 f"questions a month (about {times(vs['questions'] / a['questions_per_month'])} times this volume) "
                 f"before its "
                 f"${vs['gpu_month']:,.0f}-a-month GPU cost less than sending everything to {b['label']} on W&B "
                 f"Inference at {usd(mean(b['usd']))} a question.")
    return text, "\n".join(md)


def student_vs_large(ev: dict, b: dict | None) -> dict | None:
    """Volume at which a dedicated GPU for a smaller served model costs as much as the recommended configuration on
    serverless (its measured cost per question). Only meaningful if the smaller model could take over the traffic."""
    if not b or not b["usd"]:
        return None
    # the first benchmark of a model other than the recommended configuration's
    other = next((s for s in ev["serving"] if s["preset"] != preset_of(b["name"])
                  and s["summary"].get("dedicated_gpu_usd_per_month")), None)
    if not other:
        return None
    gpu_month = other["summary"]["dedicated_gpu_usd_per_month"]
    # the monthly volume at which serverless costs as much as that GPU: GPU $ a month / serverless $ a question
    return {"label": other["label"], "gpu_month": gpu_month, "questions": gpu_month / mean(b["usd"])}


# The business assumptions table; markdown() fills it with str.format from business_assumptions.json (same keys)
ASSUMPTIONS_MD = """| Assumption | Value |
|---|---|
| Questions per month | {questions_per_month:,} |
| Analyst time per question today | {analyst_minutes_per_question} min |
| Analyst cost | ¥{analyst_yen_per_hour:,}/hour |
| Cost of one wrong number reaching a manager | ¥{cost_per_wrong_answer_yen:,} |
| Maximum wrong-answer rate the customer accepts | {max_wrong_rate:.0%} |
| Exchange rate | ¥{yen_per_usd}/$ |

All values are invented for a demo customer (a Japanese manufacturer with 5 plants, synthetic data)."""


def next_steps(ev: dict, a: dict) -> list[str]:
    """The "What we'd do next" bullets: first the ones the evidence decides, then fixed ones."""
    b = best_group(ev)
    vs = student_vs_large(ev, b)
    out = []
    if b:
        out.append(f"Deploy {b['label']} with the guardrail, and alert when its wrong-answer or escalation rate moves "
                   "(W&B Automations on the evaluation and production runs).")
    vc = v2_cascade(ev)
    # the student-first cascade when its replays all met the limit and save more than the recommendation; otherwise
    # revisit a fine-tuned student only at the volume where its GPU would pay (student_vs_large)
    if vc and b and vc["all_meet"] and vc["saving"]["mean"] > b["saving"]["mean"]:
        be = cascade_gpu_breakeven(ev, a, vc, b)
        out.append(f"Put the fine-tuned student in front of the large model once it can be served per token; in the "
                   f"replays that cascade automated {rng(vc['automation'])} with {rng(vc['wrong'])} wrong. Train it "
                   "with W&B Serverless SFT (train_sft_serverless.py), whose adapters W&B Inference serves; the "
                   "self-hosted 4B student here stands in for it"
                   + (f". On a dedicated GPU it pays from about {round(be, -2):,.0f} questions a month" if be else "")
                   + ". Train it with the glossary in its prompt if it will run with it, and pick checkpoints on task "
                     "accuracy instead of validation loss.")
    else:
        when = f"toward {big(vs['questions'])} questions a month" if vs else "a lot"
        out.append(f"Revisit a fine-tuned student only if volume grows {when} or the data must stay on the customer's "
                   "own GPUs. Then: teach it to recover (add examples where a first query fails and the next one "
                   "fixes it), vary table aliases and schemas so it can't memorize one SQL style, and pick "
                   "checkpoints on task accuracy instead of validation loss.")
    if ev.get("gate"):
        out.append("Add the agreement gate to production: the student and the large model answer in parallel and an "
                   "answer goes out when they return the same rows (agent.answer_agreement, console route). For a new "
                   "customer database, tune the gate on 100-200 of the customer's own questions first, and run the "
                   "assistant as a draft for the analyst until a rule stays within the limit there.")
        out.append("Fix the real-data student's repeated confident mistake (it sums downtime minutes for 不良数, "
                   "defects) with a few targeted training examples. If it then meets the limit alone, the student-first "
                   "cascade that reached 98% with v2 becomes available with a student that also handles new databases.")
    # 95% Wilson upper bound with 0 errors in n questions: z² / (n + z²), z = 1.96; n = 117 gives 3.2%, n = 380 1.0%
    out += ["More evaluation questions: with ~117 questions, 0 wrong answers only proves the wrong-answer rate is "
            "below about 3% (95% Wilson bound). Showing it is below 1% needs about 380 questions with no errors.",
            "Replace the invented business assumptions with the customer's numbers and re-run business_report.py.",
            "In production, retrain on corrected escalations on a schedule (this repo's loop, or CoreWeave Model "
            "Distillation, currently in private preview)."]
    return out


# The method notes that close the report: how the evidence was made and where its numbers are optimistic
CAVEATS = ["The customer and the factory test are synthetic (no real company data). v3's tests use public databases "
           "(Spider, BIRD) in Japanese: Spider's questions are human translations (MultiSpider), BIRD's are ours "
           "(machine translation, checked automatically).",
           "On the Spider and BIRD sets, strict execution accuracy is reported next to lenient accuracy (the answer's "
           "result contains the gold result); gates and business numbers there use lenient scoring.",
           "One variable changes per run; evaluations are repeated and paired tests (compare.py) back any 'better' "
           "claim.",
           "The vllm-* configurations ran on our own H200 with vLLM, the others on W&B Inference. Cost columns use W&B Inference list prices (prices.json); the 4B "
           "student is priced as the W&B student model it stands in for (Qwen3.6-35B-A3B), and cache discounts are "
           "ignored, so costs are upper bounds.",
           "Self-hosted cost uses the on-demand GPU price in selfhosted/gpu_prices.json and vLLM's default settings, one model per "
           "GPU; reserved prices and tuning would lower it.",
           "The cascade is replayed from logged evaluations; live cascade traffic is in the production section.",
           "The agreement gate's rule was chosen on BIRD dev and applied unchanged to the other sets; its factory "
           "variant (same rows, else the large model when sure) was chosen on the factory runs themselves.",
           "Confidence thresholds are chosen on the same questions they are reported on, for every row and cascade "
           "tier alike, so automation is optimistic until checked on new questions. The self-hosted 4B student stands "
           "in for a W&B-hosted one, whose accuracy after the same data fix is not measured here."]


# ---------- results/report.md ----------

def markdown(ev: dict, a: dict, t: dict) -> str:
    """results/report.md: the bottom line, sections 1 to 9 in order, then the next steps and the caveats."""
    md = [f"# {TITLE}", "", "The full analysis, with every number rebuilt from results/. The W&B Report is the "
          "presentation's version of it (scripts/build_deck_report.py).", "",
          "## Bottom line", "", f"> {t['bottom']}", "", "## 1. The business question", "", ASSUMPTIONS_MD.format(**a), "",
          "## 2. Benchmark runs", "", t["bench"], "", t["bench_table"], "",
          "## 3. The 年度 guardrail", "", t["guard"], "", "## 4. Cascade", "", t["cascade"], "", t["cascade_table"], "",
          "## 5. Fine-tuning a 4B student", "", t["training"], "", t["failures"], "", t["mined"], "",
          "## 6. Real data: does the student hold up on databases it never saw?", "", t["v3"]["intro"], "",
          t["v3"]["table"], "", t["v3"]["results"], "",
          "## 7. A second opinion as the safety gate", "", t["gate"]["intro"], "", t["gate"]["table"], "",
          t["gate"]["results"], "",
          "## 8. Serving cost: self-hosted vs serverless", "", t["serving"], "", t["serving_table"], "",
          "## 9. Production monitoring", "", t["prod"], "", "## What we'd do next", ""] + \
         [f"- {x}" for x in next_steps(ev, a)] + ["", "## Method notes and caveats", ""] + [f"- {x}" for x in CAVEATS]
    return "\n".join(md) + "\n"


def main() -> None:
    """Read the evidence (with W&B for the training runs, unless --offline), write the text, save the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="no W&B calls (training numbers are left out)")
    args = ap.parse_args()
    a = load_assumptions(ROOT / "business_assumptions.json")
    api = None  # None tells evidence() to skip every W&B read
    if not args.offline:
        require_entity()
        import wandb  # imported only when it is used
        # the W&B public API client, used here only to read runs; a 60 s HTTP timeout instead of the SDK's 19 s
        api = wandb.Api(timeout=60)
    ev = evidence(a, api)
    t = findings(ev, a)
    (RESULTS / "report.md").write_text(markdown(ev, a, t), encoding="utf-8")
    print("wrote", RESULTS / "report.md")


if __name__ == "__main__":
    main()
