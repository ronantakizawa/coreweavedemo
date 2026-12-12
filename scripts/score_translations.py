"""Score the translation bake-off against MultiSpider's human Japanese, pick the winner, and log it to W&B.

For each model's translations of Spider's dev questions (selfhosted/translate_questions.py output): COMET (Unbabel/wmt22-comet-da,
the reference-based metric WMT uses), chrF (sacrebleu), the share of items whose values survived unchanged, and the
share still flagged after the retry. Winner: the highest COMET among models that keep at least 98% of the values.
Writes results/translate/bakeoff.json and logs the W&B run translation-bakeoff (a summary table and side-by-side
samples: English, the human Japanese, each model's Japanese).

In the workflow: selfhosted/pipeline_translate.sh runs it on the GPU VM after each candidate has translated Spider dev;
the winner then translates BIRD. bakeoff.json feeds the dataset card (publish_hf_dataset.py) and the W&B Report.
COMET is a neural metric trained to predict human quality judgments from the source, the translation and the
reference. chrF counts the character n-grams shared with the reference, so it needs no Japanese word segmentation.

Runs in its own environment (unbabel-comet pins its own torch): uv pip install unbabel-comet sacrebleu wandb.
Usage: python scripts/score_translations.py results/translate/spider_dev.*.jsonl [--no-log]
"""
import argparse
import json
import os
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "translate"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()
    from comet import download_model, load_from_checkpoint
    from sacrebleu.metrics import CHRF

    comet = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))  # downloaded from Hugging Face once
    systems = {}
    for f in args.files:  # one file per candidate model
        rows = [json.loads(line) for line in Path(f).read_text().splitlines() if line.strip()]
        if not rows or "ref" not in rows[0]:  # only files with a human reference (Spider dev) can be scored
            continue
        model = rows[0]["model"]
        # COMET scores each (source, translation, reference) triple; system_score is their mean. gpus=1: the VM's GPU
        pred = comet.predict([{"src": r["question"], "mt": r["ja"], "ref": r["ref"]} for r in rows],
                             batch_size=64, gpus=1, progress_bar=False)
        with_values = [r for r in rows if r["keep"]]  # questions that contain a value the SQL compares against
        # values_kept: among those, the share without a missing_value flag. flagged and retried: shares of all items
        # (still failing a check after the retry, and regenerated once)
        systems[model] = {
            "n": len(rows), "comet": round(float(pred.system_score), 4),
            "chrf": round(CHRF().corpus_score([r["ja"] for r in rows], [[r["ref"] for r in rows]]).score, 2),
            "values_kept": round(sum("missing_value" not in r["flags"] for r in with_values) / max(len(with_values), 1), 4),
            "flagged": round(sum(bool(r["flags"]) for r in rows) / len(rows), 4),
            "retried": round(sum(r["retried"] for r in rows) / len(rows), 4), "rows": rows,
            "scores": [round(float(s), 4) for s in pred.scores]}
        print(f"{model}: COMET {systems[model]['comet']}  chrF {systems[model]['chrf']}  values kept "
              f"{systems[model]['values_kept']:.1%}  still flagged {systems[model]['flagged']:.1%}")
    # a value the SQL compares against must survive (else the gold SQL no longer answers the question), so value
    # preservation comes first; COMET picks among the models that keep them
    ok = {m: s for m, s in systems.items() if s["values_kept"] >= 0.98}
    if ok:
        winner, rule = max(ok, key=lambda m: ok[m]["comet"]), "highest COMET among models keeping >= 98% of values"
    else:
        winner = max(systems, key=lambda m: (systems[m]["values_kept"], systems[m]["comet"]))
        rule = "no model keeps 98% of values: the one keeping the most, then COMET"
    print("winner:", winner, "|", rule)
    OUT.mkdir(parents=True, exist_ok=True)
    # the per-model numbers without the per-item rows and scores
    summary = {m: {k: v for k, v in s.items() if k not in ("rows", "scores")} for m, s in systems.items()}
    (OUT / "bakeoff.json").write_text(json.dumps({"winner": winner, "rule": rule, "systems": summary,
                                                  "metric": "Unbabel/wmt22-comet-da, chrF; references: MultiSpider ja"},
                                                 ensure_ascii=False, indent=1))
    if args.no_log:
        return
    import wandb
    # no _common here: entity and project come from the environment (pipeline_translate.sh exports .env first)
    run = wandb.init(entity=os.environ.get("WANDB_ENTITY") or None, project=os.environ.get("WANDB_PROJECT", "ja-text2sql"),
                     job_type="translation-eval", name="translation-bakeoff",
                     config={"metric": "Unbabel/wmt22-comet-da", "references": "MultiSpider dev (ja, human)",
                             "source": "Spider dev (en)", "models": sorted(systems)})
    cols = ["model", "n", "comet", "chrf", "values_kept", "flagged", "retried"]
    run.log({"bakeoff": wandb.Table(columns=cols, data=[[m] + [summary[m][c] for c in cols[1:]] for m in summary])})
    # side-by-side samples (the first 200 items): rows line up by position, since every model translated the same
    # item file and the output keeps its order
    names = sorted(systems)
    first = systems[names[0]]["rows"]
    samples = [[r["question"], r["ref"]] + [systems[m]["rows"][i]["ja"] for m in names]
               + [systems[m]["scores"][i] for m in names] for i, r in enumerate(first[:200])]
    run.log({"samples": wandb.Table(columns=["english", "human_ja"] + names + [f"comet_{m}" for m in names],
                                    data=samples)})
    for m, s in summary.items():
        run.summary[f"{m}/comet"], run.summary[f"{m}/chrf"] = s["comet"], s["chrf"]
        run.summary[f"{m}/values_kept"] = s["values_kept"]
    run.summary["winner"] = winner
    run.finish()


if __name__ == "__main__":
    main()
