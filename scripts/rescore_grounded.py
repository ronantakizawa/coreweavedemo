"""Re-score whether answers are grounded, with the scorer's date fix, from the evaluations' Weave traces.

answer_grounded (src/ja_sql/scorers.py) checks that every number an answer states is in its query result. Its first
version read the dates an answer writes out as numbers: gpt-oss-120b states the period it summed as
「2024-04-01 から 2025-03-31」 (written with non-breaking hyphens), so the day 31 counted as a number the query never
returned, and most of its factory answers failed the check. The answers and their result rows are kept in Weave, not
in results/, so this reads them back and scores them again with the current scorer.

For each results name given, the newest evaluation of that name (run_eval.py's EvaluationLogger name: ..._t0 is
...-t0) and each of its predictions: an Evaluation.predict_and_score call, with the question in and the agent's output
and the logged scores out. A prediction is matched to its results record by the question, the final SQL and the token
counts. Writes results/grounded/<name>.jsonl, one line a question: its id, grounded (re-scored), grounded_logged (the
logged score, as in results/<name>.jsonl) and unmatched_numbers; prints both rates. Reading is the only use of W&B:
weave.finish() stops tracing before the scorer runs, so nothing is logged to the project.

The W&B Report's slide on comparing evaluations reads results/grounded/ (factory test and Spider dev, run 1, both
models; pipeline_coreweave.sh step 4).

Usage: python scripts/rescore_grounded.py gpt-oss-120b-glossary-n3_t0 sft-qwen38-27b-glossary-n3_t0 ...
"""
import argparse
import json
import re

from _common import RESULTS, WEAVE_PROJECT, read_jsonl
from ja_sql.scorers import answer_grounded


def predictions(client, evaluation: str) -> list[dict]:
    """The question, logged scores and agent output of every prediction in the newest evaluation with this name, as
    plain JSON (Weave's dicts and lists converted, so they outlive the client)."""
    by_op = lambda op: {"$expr": {"$contains": {"input": {"$getField": "op_name"},  # noqa: E731
                                                "substr": {"$literal": op}}}}
    roots = client.get_calls(filter={"trace_roots_only": True}, limit=600, query=by_op("Evaluation.evaluate"),
                             sort_by=[{"field": "started_at", "direction": "desc"}])
    root = next(c for c in roots if c.display_name == evaluation)
    print(f"{evaluation}: evaluation {root.id}")
    calls = client.get_calls(filter={"trace_ids": [root.trace_id]}, limit=5000,
                             query=by_op("Evaluation.predict_and_score"))
    out = []
    for c in calls:
        o = json.loads(json.dumps(c.output, ensure_ascii=False, default=str))  # {output, scores, model_latency}
        out.append({"question": c.inputs["example"]["question"], **o})
    return out


def key(question: str, sql, input_tokens, output_tokens) -> tuple:
    """What identifies an answer in both places: Spider dev asks some questions twice, so the question alone doesn't."""
    return question, sql, input_tokens, output_tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="results names, e.g. gpt-oss-120b-glossary-n3_t0")
    args = ap.parse_args()
    import weave
    client = weave.init(WEAVE_PROJECT)
    got = {name: predictions(client, re.sub(r"_t(\d+)$", r"-t\1", name)) for name in args.names}
    weave.finish()  # from here on, op calls (the scorer is one) run without being logged
    out_dir = RESULTS / "grounded"
    out_dir.mkdir(exist_ok=True)
    for name, preds in got.items():
        records = read_jsonl(RESULTS / f"{name}.jsonl")
        assert len(preds) == len(records), (name, len(preds), len(records))
        by_key: dict[tuple, list[dict]] = {}
        for p in preds:
            eff = p["scores"]["efficiency"]
            by_key.setdefault(key(p["question"], p["output"].get("sql"), eff["input_tokens"], eff["output_tokens"]),
                              []).append(p)
        rows = []
        for r in records:
            p = by_key[key(r["question"], r["sql"], r["input_tokens"], r["output_tokens"])].pop()
            logged = p["scores"]["answer_grounded"]["grounded"]
            assert logged == r["grounded"], (name, r["id"])  # the same answer as the results record
            now = answer_grounded(p["output"])
            rows.append({"id": r["id"], "grounded": now["grounded"], "grounded_logged": logged,
                         "unmatched_numbers": now["unmatched_numbers"]})
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        n = len(rows)
        print(f"{name}: {n} answers; grounded {100 * sum(x['grounded_logged'] for x in rows) / n:.1f}% as logged, "
              f"{100 * sum(x['grounded'] for x in rows) / n:.1f}% re-scored")


if __name__ == "__main__":
    main()
