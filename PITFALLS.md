# Pitfalls to avoid

Mistakes from my earlier GPU and ML projects, plus platform problems found while building this demo, each with the rule that prevents it. Check this list before every run and before the interview. `PLAN.md` §3 maps each rule to the code that applies it.

## A. Measuring performance

1. **Optimize MFU, not GPU utilization.**
   - Turning gradient checkpointing off made training 10.6% faster and used 24% less energy per token, yet GPU utilization fell from 80% to 77%. "Utilization" only shows whether the GPU is busy, not whether it does useful work.
   - Rule: report **MFU** (model FLOPs utilization) and tokens/s per GPU. Use utilization only as a health check.
   - Code: `MFUCallback` in `selfhosted/train_sft_local.py`, with the formula in its docstring. Recomputed FLOPs are not counted; counting them would be HFU (hardware FLOPs utilization).
2. **For the agent, the efficiency measure is correct answers per dollar.** It isn't tokens/s or GPU time. Report `usd_per_correct` and p50/p95 latency.
3. **Time end to end.** An earlier benchmark timed only the GPU kernel, ran once, with no warm-up. Here latency is measured per question, including tool calls, over all questions.
4. **Don't confuse goodput with MFU.** Goodput is the share of GPU time that does useful work after failures and restarts. MFU is the useful FLOPs as a share of peak. Define both on the slide if you use them.
5. **Bus bandwidth isn't network speed.** nccl-tests bus bandwidth is a normalized figure, so it can exceed the link speed. Don't quote it as bytes on the wire.

## B. Experiment design

6. **List every baseline before training.** Self-consistency (several samples, keep the majority answer) was added last in the Soperator lab. It then beat the fine-tune on accuracy at 7.8× the cost. Here, every configuration already uses 3-sample voting (for confidence), and the prompt fix (`--glossary`) and the untrained cheap model are baselines, all with their cost.
7. **Write the claim and the held-out set before training.** Training on 12K SynSQL examples gave +10 points in-distribution and nothing on BIRD. Here the eval database is never trained on, and BIRD is only a regression check.
8. **Change one variable per run.** An FP8 test changed the weights and the KV cache at once, so the cause of the drop stayed unknown. Use the experiment matrix in `PLAN.md` §4.
9. **Match the reference to the scaled run.** A 1-GPU reference used a different global batch than the 2-node run, so scaling efficiency couldn't be computed. Keep the global batch fixed and log `world_size`.
10. **Estimate memory, or run one step, before a timed run.** A run without checkpointing ran out of memory on step 1.
11. **Measure at the resolution of the difference you claim.** A coarse load grid with 3 seeds couldn't separate two models. Repeat with `--trials 3` and report the interval.
12. **Don't confound comparisons.** Every system uses `max_steps=10` and the same scorer. An earlier comparison ran 1 GPU against 2 GPUs on shared nodes, with a queue cap that rejected requests. Here every system gets the same tools, `max_steps`, temperature, concurrency and scorer. API errors are counted separately, not as wrong answers.

## C. Evaluation and statistics

13. **Run the paired test before claiming significance.** I once claimed significance from standard errors before running the right test. Use `compare.py`: McNemar's exact test plus a paired bootstrap on the same questions.
14. **Score what matters, not formatting.** Strict GSM8K dropped from 76.65% to 63.61% mostly because of answer-format drift. Here results are compared by executing the SQL, and a ratio given as a percentage gets its own failure type.
15. **Fix harness mismatches before blaming the model.** A missing chat template made gsm8k score 0.0. vLLM rejects more than 4 stop strings, so HumanEval failed with HTTP 400. Smoke-test every model with `--limit 5`. Watch `truncated`, `no_sql` and `api_errors`.
16. **Check the judge before trusting it.** Measure the LLM judge's precision and recall on labelled data (`run_eval.py --judge`) before using it as a Signal or reward.
17. **Never test on training data.** The official ART•E notebook's "test the model" cell uses `training_scenarios[0]`, a question it trained on. Evaluate only on the held-out set.

## D. Data and leakage

18. **Split by entity, then verify the split.** My `github-codereview` dataset claims a by-repo split.
    - **The leak:** 54 repos appear in both train and test, and 39% of test comments appear word for word in train.
    - **The duplicates:** stale shard files from an earlier upload doubled about a third of the training rows (334K rows, 220K unique).
    - **Rule:** split by key and assert the splits don't overlap (`make_data.py`, `mine_failures.py`). Always count unique rows, and check for leftover files after re-uploading.
19. **Watch near-duplicate leakage.** The same query worded differently counts as a leak. Splits here are made by query key, not by question text.
20. **Guard against empty results.** An empty prediction can "match" an empty gold result. In SkyRL-SQL, 44% of 653 training tasks gave full reward to any query returning no rows. Gold results here are non-empty by construction.
20a. **Demonstrations must show the full procedure.** The first version of the SFT data listed the tables and then wrote the correct SQL without looking up any columns. That teaches the model to guess column names. Every demonstration now calls `get_schema` for each table it uses.
20b. **Score meaning, not layout.** A correct query with columns in a different order, or a top-3 answer with only the names, must count as correct (`same_result_lenient`).
21. **Check licenses before mixing data.** BIRD is CC BY-SA 4.0, so it stays out of anything redistributed. The data here is synthetic.

## E. Training and checkpoints

22. **Choose the checkpoint on validation, not the last step.** In the code-review fine-tune, epoch 2 overfit: step 1200 beat the final checkpoint. Validate every N steps and promote the best one with an alias.
23. **Check trainable-parameter dtypes on step 1.** PEFT kept LoRA adapters in fp32 on a bf16 base, and the casts cost 11.6% of GPU time. `selfhosted/train_sft_local.py` prints the dtypes.
24. **Pin the environment.** Unpinned virtual environments broke runs. Pin package versions and log the git revision in the run config.
25. **Size the training data to the claim.** About 600 prompts is the published scale for multi-turn SQL training (SkyRL-SQL). We have 166, so expect small gains and say so.
25a. **Don't add techniques the brief doesn't need.** RL isn't required, and its failure modes (reward design, groups where every attempt scores the same) are hard to debug live. SFT is the training method here; RL is the "next step" answer.

## F. Reliability and operations

26. **Save results as you go.** A late crash discarded all MMLU results in an earlier run, and a teardown deleted the outputs. Here each trial is written locally and logged as a W&B Artifact as soon as it finishes.
27. **Test the monitors with a known failure.** In the Soperator lab, default health checks reported "pass" without testing anything. `simulate_traffic.py` injects unanswerable questions, and the Signals must tag them.
28. **Scale first, then start the load.** Kept-alive connections stay on the first replica, so new replicas got no traffic.
29. **Give health probes enough time.** SGLang's `/health` runs a 1-token generation, and a 1 s timeout marked busy pods NotReady.
30. **Check capacity and region before planning.** Tokyo's p5 Spot placement score was 1/10 on the day the run was planned. For this demo, confirm Serverless Training is available in your region and that each model ID is still in the catalogue.

## G. Platform problems for this project

31. **Weave versions:** Weave 0.53.9 and older fail at `weave.init()` with newer OpenTelemetry exporters, and ART 0.5.24 needs Weave ≥ 0.54.0. Use the pinned versions.
32. **Model catalogue drift:** W&B's own SQLFixer example uses `OpenPipe/Qwen3-14B-Instruct`, which Serverless Training no longer offers. Check `src/ja_sql/models.py` against the catalogue before the demo.
33. **Serverless SFT shows no GPU system metrics.** Use the local TRL run for system metrics and MFU, and say why.
34. **Remote-scorer Signals need a public HTTPS endpoint.** An org admin must enable them and add the host to an allowlist. Do a security review first, or skip them.
35. **Cost control:** set a spending cap. Inference, training GPU-hours and checkpoint storage are billed separately, and only 5 GB of storage is free. Delete weak checkpoints.

## G2. Business framing

38a. **Lead with the business decision, not the model metric.** A customer decides on trust (wrong answers that reach a manager), time saved and cost. Accuracy is supporting detail.
38b. **Never auto-answer everything.** Escalate when the 3 samples disagree, and pick the threshold at the customer's wrong-answer limit. Three samples can still agree on a wrong answer, and the wrong-answer rate shows how often.
38c. **State every business assumption in one file** (`business_assumptions.json`) and show the sensitivity. Invented numbers presented as facts would undo the whole demo.
38d. **Count all the cost.** Confidence uses 3 samples, so the AI cost per question is about 3×. Escalated questions still cost analyst time, and wrong answers carry their own cost.
38e. **Missing prices make the savings wrong.** Fill in `PRICES_JSON`; the scripts warn if it's empty. In a cascade, a question that reaches the large model costs both tiers, and its cost is blank if either model has no price.
38f. **Agreement isn't correctness.** Three samples can share the same misreading of 年度. Report confident-wrong answers separately, and show what the 年度 guardrail prevented, its false alarms and what it missed.
38g. **Check a rule against the gold data before trusting it.** The guardrail raises 0 false alarms on the 390 gold queries; re-check after changing the question templates or the date parsing.
38h. **Don't compare a cascade at a threshold it never chose.** Each tier uses the threshold picked on its standalone run; the cascade's own numbers are what it did, not a new threshold search.
38i. **State the replay assumption.** The cascade is replayed from logged runs and assumes each tier behaves the same on the questions it receives. Confirm with a short live run (`simulate_traffic.py --fallback`).

## H. Presenting

36. **Don't overclaim.**
    - Say "built and benchmarked", not "ran in production".
    - Present this as your first W&B project, built for the demo.
    - Use only personal accounts, personal compute and synthetic data. Nothing from AWS.
37. **Report negative results honestly.** "Fine-tuning didn't beat the prompt fix on this data, and here's how the instrumentation showed it" is still a good demo.
38. **Keep a fallback.** Have a recorded run of the live parts, and the ART•E notebook result, in case the API is slow during the interview.
