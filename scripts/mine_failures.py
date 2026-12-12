"""Turn failed production turns into training data, versioned with lineage.

Input: results/traffic_log.jsonl (from simulate_traffic.py). In production you would pull the turns
the Signals flagged (Weave API or the W&B MCP server) and have an analyst correct the SQL; here the
gold SQL stands in for that reviewed correction.

Output artifacts:
  factory-traffic-failures  the failed turns with their category and failure type
  sft-gold-plus-mined       logistics demonstrations + corrected factory traffic failures (one .jsonl), for run S3

Leakage guard: traffic keys are disjoint from eval keys by construction (make_data.py asserts it);
this script asserts it again before writing anything.

In the workflow: simulate_traffic.py writes the log, this script mines it, and train_sft_serverless.py trains on
sft-gold-plus-mined (run S3). The run declares factory-traffic and sft-gold as inputs and logs both outputs, so W&B
lineage shows the loop from production failures to training data.

Usage: python scripts/mine_failures.py
"""
from collections import Counter

import wandb

from _common import DATA, ENTITY, PROJECT, RESULTS, read_jsonl, write_jsonl
from ja_sql.scorers import execution_accuracy
from make_data import gold_trajectory


def main() -> None:
    # turns with a gold query: the unanswerable questions simulate_traffic.py injects have none to learn from
    log = [r for r in read_jsonl(RESULTS / "traffic_log.jsonl") if r.get("gold_sql")]
    # the held-out test's query keys (a key names the underlying query, category + parameters, whatever the wording)
    eval_keys = {r["key"] for r in read_jsonl(DATA / "factory_eval.jsonl")}
    failures = []
    for r in log:
        # score the turn's final SQL against the gold query with the evaluations' own scorer
        s = execution_accuracy(r, r["gold_sql"], r["ordered"], r["db"], r["category"])
        # A production failure is a wrong automatic answer or an escalation: both cost the business.
        if not s["correct"] or r.get("escalated"):
            failures.append({**r, "failure_type": s["failure_type"] if not s["correct"] else "escalated"})
    assert not ({f["key"] for f in failures} & eval_keys), "a mined failure overlaps the eval set"
    print(f"{len(failures)}/{len(log)} traffic turns failed:", dict(Counter(f["failure_type"] for f in failures)))

    # the failed turns, for review (build_report.py also reads this file)
    write_jsonl(RESULTS / "traffic_failures.jsonl",
                [{k: f[k] for k in ("id", "key", "category", "question", "sql", "failure_type")} for f in failures])
    # one correct demonstration per failure: list the tables, read their schemas, run the gold SQL, answer
    mined = [gold_trajectory(f) for f in failures]
    base = read_jsonl(DATA / "sft_gold.jsonl")  # the logistics demonstrations (sft-gold)
    write_jsonl(DATA / "sft_gold_plus_mined.jsonl", base + mined)

    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="mine-failures")
    # inputs first, then the two outputs: together they are the lineage edges of this step
    run.use_artifact("factory-traffic:latest")
    run.use_artifact("sft-gold:latest")
    fa = wandb.Artifact("factory-traffic-failures", type="dataset",
                        metadata={"failed": len(failures), "turns": len(log),
                                  "by_type": dict(Counter(f["failure_type"] for f in failures))})
    fa.add_file(str(RESULTS / "traffic_failures.jsonl"))
    run.log_artifact(fa)
    sa = wandb.Artifact("sft-gold-plus-mined", type="dataset", metadata={"rows": len(base) + len(mined),
                                                                         "mined_rows": len(mined)})
    sa.add_file(str(DATA / "sft_gold_plus_mined.jsonl"))
    run.log_artifact(sa)
    run.finish()


if __name__ == "__main__":
    main()
