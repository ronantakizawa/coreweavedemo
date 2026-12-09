"""Re-apply the current 年度 guardrail to logged evaluation results, without new model calls.

The guard's verdict is stored on every record when an evaluation runs. When the guard's rules change, this recomputes
each record's verdict from its question and final SQL (calendar_check is deterministic), keeps the previous one as
guard_verdict_v1, and rewrites the file; with --wandb it also updates the business and guard measures in the
matching W&B evaluation runs' summaries (biz/*, biz_noguard/*, guard/*), so the report's panels match the files.

2026-12-09 (guard v2): a month or year bound compared with full dates now counts as excluding its own month or year
(BETWEEN '2025-04' AND '2026-03' drops March); the question parser checks only one closed period and defers to
hints, which removed all 94 false alarms on the Spider/BIRD sets. The factory verdicts don't change.

Usage: python scripts/reguard.py results/*.jsonl results/lenient/*.jsonl [--wandb]
"""
import argparse
import json
from pathlib import Path

from _common import ENTITY, PROJECT, ROOT, read_jsonl
from ja_sql.business import guard_effect, load_assumptions, summarize
from ja_sql.calendar_guard import calendar_check


def reguard(path: Path) -> int:
    recs = read_jsonl(path)
    changed = 0
    for r in recs:
        new = calendar_check(r.get("question", ""), r.get("sql"))["verdict"] if r.get("sql") else "n/a"
        if new != r.get("guard_verdict"):
            r.setdefault("guard_verdict_v1", r.get("guard_verdict"))
            r["guard_verdict"] = new
            changed += 1
    if changed:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    return changed


def measures(recs: list[dict], a: dict, guard: str) -> dict:
    biz, nog = summarize(recs, a, guard=guard), summarize(recs, a, guard="off")
    out = {f"biz/{k}": v for k, v in (biz["chosen"] | biz["value"]).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    out |= {f"biz_noguard/{k}": v for k, v in (nog["chosen"] | nog["value"]).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}
    t = biz["chosen"]["threshold"]
    out |= {f"guard/{k}": v for k, v in guard_effect(recs, threshold=1.0 if t is None else t, guard=guard).items()
            if v is not None}
    out["guard/unverifiable"] = sum(r["guard_verdict"] == "unverifiable" for r in recs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--wandb", action="store_true", help="update the matching evaluation runs' summaries")
    args = ap.parse_args()
    a = load_assumptions(ROOT / "business_assumptions.json")
    touched = []
    for f in args.files:
        n = reguard(f)
        if n:
            print(f"{f}: {n} verdicts changed")
            if f.parent.name == "results":  # the evaluation runs summarized the strict files
                touched.append(f)
    print(f"{len(touched)} result files changed")
    if args.wandb and touched:
        import wandb
        api = wandb.Api(timeout=120)
        for f in touched:
            stem = f.stem  # <config>_t<trial>
            name = "eval-" + stem[: stem.rfind("_t")] + "-t" + stem[stem.rfind("_t") + 2:]
            runs = list(api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": name}))
            m = measures(read_jsonl(f), a, runs[0].config.get("guard", "mismatch") if runs else "mismatch")
            for run in runs:
                run.summary.update(m | {"rescored": "guard v2 (scripts/reguard.py)"})
            print(f"  {name}: {len(runs)} run(s) updated")


if __name__ == "__main__":
    main()
