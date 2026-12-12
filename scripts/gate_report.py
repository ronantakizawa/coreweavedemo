"""Safety gates compared on logged evaluations: which answers can go out without an analyst?

Today's gate is one model agreeing with itself (3 samples) plus the 年度 guardrail. On unfamiliar real databases it
automates nothing at the customer's wrong-answer limit, for the small and the large model alike: at ~50% accuracy,
three samples that agree are still wrong too often. A second opinion from a different model is stronger evidence,
because the two models' mistakes differ. From two evaluations on the same questions (student and large model) this
replays, with no new model calls:

  large-only                    the large model when its own samples agree (its best threshold within the limit)
  student-only                  the same for the student
  cascade                       student first, then the large model, then an analyst (as cascade_report.py)
  agree                         automate when the two models' final queries return the same result
  agree, both unanimous         ... and each model's own samples all agreed
  agree, else large             agreement, or else the large model alone when confident
  agree (unanimous), else large

all with the 年度 guardrail. Agreement runs both final queries on the database, as the live gate does
(agent.answer_agreement), and compares the results with ja_sql.sqlcheck.results_agree: the same rows, in any row order
(and any column order, up to 4 columns). It is deliberately strict: also accepting an answer whose columns hold the
other's (the containment check, result_contains) let 8.9% wrong answers through on the manufacturing test, against 5.2%.

Choosing the rule without tuning to the test: the rule with the most automation within the limit on --choose-on
(a development test set) is applied unchanged to the other sets. Factory runs repeated 3 times count as one set
(mean over runs; within the limit in every run).

Inputs: run_eval.py results files (strict, or the lenient copies from rescore_lenient.py) and the test sets in data/,
which give each question's database. Writes results/gate/<name>.json (build_report.py, section 7) and, with --log,
a W&B run and Artifact of the same name. selfhosted/analyze_v3.sh and analyze_v31.sh run it.

Usage:
  python scripts/gate_report.py --pair factory_eval:t0 results/S_t0.jsonl results/L_t0.jsonl ... \\
      --pair bird_dev_ja results/lenient/S-bird_dev_ja_t0.jsonl results/lenient/L-bird_dev_ja_t0.jsonl \\
      --db-root <copy of the VM's ~/v3db> --choose-on bird_dev_ja --name gate-report [--log]
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

from _common import DATA, ENTITY, PROJECT, RESULTS, ROOT, read_jsonl
from ja_sql.agent import db_path
from ja_sql.business import (agreement_records, cascade_records, decided_measures, load_assumptions, monthly_value,
                             summarize)
from ja_sql.sqlcheck import results_agree, run_sql

# where the test databases were on the GPU VM that built the test sets: build_mix.py stored absolute paths
VM_ROOT = "/home/demo/v3db"
# the gates compared, in the order of the list above
POLICIES = ["large-only", "student-only", "cascade", "agree", "agree, both unanimous", "agree, else large",
            "agree (unanimous), else large"]


def agree_one(job: tuple) -> bool:
    """Do the student's and the large model's final queries return the same result on this question's database?

    Runs in a worker process, so it takes one tuple: (student record, large-model record, database, local copy of the
    VM's databases). What counts as the same result is ja_sql.sqlcheck.results_agree, the rule the live gate uses.
    """
    s, b, db, root = job
    if not s.get("sql") or not b.get("sql"):  # a model without a final query can't agree
        return False
    # a VM path is moved under the local copy; a factory name resolves under data/ (agent.db_path)
    path = db.replace(VM_ROOT, root, 1) if db.startswith(VM_ROOT) else db_path(db)
    rs, _, es = run_sql(path, s["sql"])
    rb, _, eb = run_sql(path, b["sql"])
    return es is None and eb is None and results_agree(rs, rb)  # a query error never agrees


def evaluate(student: list[dict], large: list[dict], agree: dict, a: dict) -> list[dict]:
    """Every policy's business measures on one pair of evaluations."""
    lim = a["max_wrong_rate"]
    # each model alone: its best threshold within the limit, with the 年度 guardrail (None: no threshold meets it)
    ss, sl = summarize(student, a), summarize(large, a)
    t_s, t_l = ss["chosen"]["threshold"], sl["chosen"]["threshold"]
    rows = []

    def add(name: str, recs: list[dict] | None = None, chosen: dict | None = None, usd: float | None = None):
        """Append one policy's row: from replayed records (measured as the policy decided), or from a point the
        threshold search chose (chosen and usd)."""
        if recs is not None:
            chosen = decided_measures(recs, lim)
            costs = [r["cost_usd"] for r in recs]
            # one missing price makes the cost unknown rather than silently lower
            usd = sum(costs) / len(costs) if all(c is not None for c in costs) else None
        v = monthly_value(chosen, usd, a)
        # the path each question took: student, agree, large or analyst
        tiers = [r.get("tier") for r in recs] if recs else []
        rows.append({"policy": name, "automation": chosen["automation_rate"], "wrong": chosen["wrong_rate"],
                     "escalated": chosen["escalation_rate"], "meets_target": chosen["meets_target"],
                     "usd_per_question": usd, "monthly_saving_yen": v["monthly_saving_yen"],
                     "agree_share": sum(t == "agree" for t in tiers) / len(tiers) if tiers else None,
                     "large_alone_share": sum(t == "large" for t in tiers) / len(tiers) if tiers else None})

    add("large-only", chosen=sl["chosen"], usd=sl["usd_per_question"])
    add("student-only", chosen=ss["chosen"], usd=ss["usd_per_question"])
    # 1.01: a tier with no threshold within the limit never answers (confidence is at most 1), so it only passes
    # its questions on
    add("cascade", cascade_records([("student", student, t_s if t_s is not None else 1.01),
                                    ("large", large, t_l if t_l is not None else 1.01)]))
    # the agreement gates: both models answer every question, so each costs both models (agreement_records)
    add("agree", agreement_records(student, large, agree))
    add("agree, both unanimous", agreement_records(student, large, agree, unanimous=True))
    # else large: when the models disagree, the large model alone if confident at its own threshold (t_l None: never)
    add("agree, else large", agreement_records(student, large, agree, large_threshold=t_l))
    add("agree (unanimous), else large", agreement_records(student, large, agree, unanimous=True, large_threshold=t_l))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # repeatable: one --pair per test set, and one per run when a set was evaluated several times
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("SET[:RUN]", "STUDENT", "LARGE"),
                    help="a test set (data/<set>.jsonl), optionally :run for repeated runs, and the two result files")
    ap.add_argument("--db-root", help="local copy of the VM's ~/v3db (needed for the Spider/BIRD test sets)")
    ap.add_argument("--choose-on", help="the test set whose best rule within the limit is applied to the others")
    ap.add_argument("--name", default="gate-report")
    ap.add_argument("--log", action="store_true")
    args = ap.parse_args()
    a = load_assumptions(ROOT / "business_assumptions.json")
    out_dir = RESULTS / "gate"
    out_dir.mkdir(exist_ok=True)
    pairs = []
    with mp.Pool() as pool:
        for label, fs, fl in args.pair:
            split = label.split(":")[0]  # SET[:RUN] -> SET; :RUN only tells repeated runs apart
            items = {r["id"]: r for r in read_jsonl(DATA / f"{split}.jsonl")}  # the test set: each question's database
            student = read_jsonl(Path(fs))
            large = {r["id"]: r for r in read_jsonl(Path(fl))}
            student = [r for r in student if r["id"] in large]  # only questions both models answered
            # both final queries of every question, run in parallel worker processes (the BIRD databases are slow)
            flags = pool.map(agree_one, [(r, large[r["id"]], items[r["id"]]["db"], args.db_root or "")
                                         for r in student], chunksize=8)
            agree = {r["id"]: bool(f) for r, f in zip(student, flags)}
            rows = evaluate(student, list(large.values()), agree, a)
            # scoring: lenient when the student's file is under results/lenient/
            pairs.append({"label": label, "set": split, "student": Path(fs).stem, "large": Path(fl).stem,
                          "scoring": "lenient" if "lenient" in Path(fs).parts else "strict", "n": len(student),
                          "agree_rate": sum(agree.values()) / len(agree), "agree": agree, "rows": rows})
            print(f"\n{label} ({len(student)} questions; the two models agree on {pairs[-1]['agree_rate']:.1%})")
            print(f"  {'policy':32s} {'automated':>9s} {'wrong':>7s} {'escal.':>7s}  {'$/q':>8s}  {'saving/mo':>11s}")
            for r in rows:
                usd = f"{r['usd_per_question']:.5f}" if r["usd_per_question"] is not None else "-"
                print(f"  {r['policy']:32s} {r['automation']:9.1%} {r['wrong']:7.2%} {r['escalated']:7.1%}  {usd:>8s}"
                      f"  ¥{r['monthly_saving_yen']:>10,}{'' if r['meets_target'] else '  over the limit'}")

    def by_set(policy: str) -> dict:
        """Per test set: mean measures over its runs, and whether every run stayed within the limit."""
        sets = {}
        for p in pairs:
            r = next(x for x in p["rows"] if x["policy"] == policy)
            sets.setdefault(p["set"], []).append(r)
        return {s: {"automation": sum(r["automation"] for r in rs) / len(rs), "wrong": sum(r["wrong"] for r in rs) / len(rs),
                    "all_meet": all(r["meets_target"] for r in rs), "runs": len(rs)} for s, rs in sets.items()}

    summary = {p_: by_set(p_) for p_ in POLICIES}
    chosen = None
    if args.choose_on:
        # The rule is picked on one set and judged on the others, so its results there aren't tuned to them: among
        # the rules within the limit in every run of --choose-on, the one with the most automation. max() compares
        # (automation, name), so a tie goes to the name that sorts last.
        ok = [(summary[p_][args.choose_on]["automation"], p_) for p_ in POLICIES
              if args.choose_on in summary[p_] and summary[p_][args.choose_on]["all_meet"]]
        chosen = max(ok)[1] if ok else None
        print(f"\nChosen on {args.choose_on}: {chosen}")
        if chosen:
            for s, m in summary[chosen].items():
                print(f"  {s:18s} automated {m['automation']:.1%}, wrong {m['wrong']:.2%}"
                      f"{'' if m['all_meet'] else ' (over the limit)'}{' [chosen here]' if s == args.choose_on else ''}")
    out = {"name": args.name, "max_wrong_rate": a["max_wrong_rate"], "choose_on": args.choose_on, "chosen": chosen,
           "summary": summary, "pairs": pairs}
    (out_dir / f"{args.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", out_dir / f"{args.name}.json")
    if args.log:
        import wandb
        run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="gate-report", name=args.name,
                         config={"choose_on": args.choose_on, "pairs": [p["label"] for p in pairs],
                                 "max_wrong_rate": a["max_wrong_rate"]})
        # one table row per (test set run, policy); the "set" column holds the pair's label, run included
        cols = ["set", "student", "large", "scoring", "policy", "automation", "wrong", "escalated", "meets_target",
                "usd_per_question", "monthly_saving_yen", "agree_share", "large_alone_share"]
        run.log({"policies": wandb.Table(columns=cols, data=[
            [p["label"], p["student"], p["large"], p["scoring"]] + [r[c] for c in cols[4:]] for p in pairs for r in p["rows"]])})
        # the chosen rule, and its per-set results as flat <set>/<measure> keys that report panels can read
        run.summary.update({"chosen_policy": chosen or "none"} | {
            f"{s}/{k}": v for s, m in (summary.get(chosen) or {}).items() for k, v in m.items()})
        art = wandb.Artifact(args.name, type="results", metadata={"chosen": chosen, "choose_on": args.choose_on})
        art.add_file(str(out_dir / f"{args.name}.json"))
        run.log_artifact(art)
        run.finish()


if __name__ == "__main__":
    main()
