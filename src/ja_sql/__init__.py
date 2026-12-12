# ja_sql: the core library of the Japanese text-to-SQL analytics assistant. A plant manager asks a question in Japanese;
# a tool-calling agent answers it with SQL over SQLite, samples 3 answers and measures their agreement, checks the
# period with the 年度 guardrail, and hands what it isn't sure of to an analyst. The scripts (scripts/), the tests
# and the demo console (app/) import these modules; the package has no entry point of its own.
# The modules, in workflow order:
#   domains.py, db.py   the two synthetic databases: factory (the customer's, eval only), logistics (training only)
#   questions.py        templated Japanese questions with gold SQL, split by query key so no query leaks across splits
#   agent.py            the agent and its tools (list_tables, get_schema, run_sql), the 3-sample vote, the decision to
#                       answer or escalate, the guarded answer (a Weave guardrail), and SqlAgent (the Weave Model)
#   sqlcheck.py         read-only SQL with a timeout, and result comparison (scoring and the vote)
#   calendar_guard.py   the 年度 guardrail: the period the question names vs the date bounds in the SQL (a Weave scorer)
#   scorers.py          Weave scorers: execution accuracy with failure types, grounding, efficiency, an LLM judge
#   models.py           model presets (W&B Inference) and per-token prices
#   business.py         evaluation records -> safe automation, wrong answers, escalation, monthly value in yen
#   stats.py            Wilson intervals, McNemar's exact test, a paired bootstrap
