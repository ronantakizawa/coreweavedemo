# Demo: questions and queries, ready to paste

Everything here runs on the factory database the test asks about. The answers were computed from the database itself.

## Where the database runs

The SQL database is **local**: `data/factory.db`, a single SQLite file on this machine, built by `make data` (the same
bytes every time). There is no database server to start or keep running:

- **The console opens the file itself:** the agent's tools open it read-only, inside the console's own Python process,
  for each tool call
- **The model never connects to it:** the model on W&B Inference sends tool calls (`list_tables`, `get_schema`,
  `run_sql`); the console runs them on the file and sends back only the rows
- **So it's there whenever the console is:** run the demo from this laptop and the database is reachable; no data leaves
  it except the rows a query returns

## Before the demo

```bash
make data    # only if data/factory.db is missing (a fresh clone): offline, a few seconds
make demo    # the console at http://localhost:8501 (needs .env: WANDB_API_KEY and WANDB_ENTITY)
```

In a second terminal, the database itself, read-only, shown as tables:

```bash
/usr/bin/sqlite3 -readonly -box data/factory.db
```

Paste any query from part 2, and `.quit` to leave. Use macOS's `/usr/bin/sqlite3` (3.51): an older `sqlite3` earlier
on the PATH (Anaconda's 3.41) misaligns Japanese columns.

Console settings for 1a to 1c: model **gpt-oss-120b** (`CONSOLE_MODEL` in `.env` picks the one it starts on) or
**sft-qwen38-27b** (the fine-tuned 27B); the rest as the console starts: 3 samples, *Answer when* **all samples
agree**, 年度 guardrail **mismatch**, the glossary **on**.

## 1. Questions for the agent

Paste one into the question box and press **Ask the assistant**.

### 1a. Answered right every time

Both models answered these right, all 3 samples agreeing, in all 3 stored runs of the factory test
(`results/sft-qwen38-27b-glossary-n3_t*.jsonl`, `results/gpt-oss-120b-glossary-n3_t*.jsonl`).

| # | Question | What it shows | Right answer |
|---|---|---|---|
| 1 | 電子部品について、2025年度の生産数の合計を出してください。 | 年度: April 2025 to March 2026 | 96,645 |
| 2 | 2025年度上期の仙台工場の不良数の合計は？ | 上期: the first half, April to September 2025 | 842 |
| 3 | 名古屋工場について、2024年度第2四半期の設備停止時間（分）を原因ごとに集計して。 | 四半期: Q2 of fiscal 2024 is July to September 2024; downtime by cause | 品質異常 140, 材料不足 887, 段取り替え 261, 設備故障 366 |
| 4 | 福岡工場の2025年の生産数を合計してください。 | 2025年 (no 度): the calendar year, January to December 2025 | 50,087 |
| 5 | 令和7年5月の生産数の合計は？ | 令和7年 = 2025 | 21,186 |
| 6 | 2025年度の不良数が多い製品トップ3を多い順に。 | a top 3, in order | 電源ユニット 940, ステンレスシャフト 914, アルミ筐体 895 |

### 1b. Era years (和暦), converted before the model reads them

Tested on Dec 16 after the era-year fix: both models right, all 3 samples agreeing.

| # | Question | What it shows | Right answer |
|---|---|---|---|
| 7 | 令和7年の東京第一工場の不良数の合計は？ | 令和7年 alone is the calendar year 2025 (before the fix the 27B read it as a fiscal year) | 812 |
| 8 | R7年度第1四半期の大阪工場の原因別の設備停止時間（分）の合計は？ | R7年度 = fiscal 2025; Q1 is April to June 2025 | 品質異常 448, 材料不足 195, 段取り替え 476, 設備故障 712 |
| 9 | 令和六年度の工場別の生産数の合計を教えてください。 | an era year in kanji: 令和六年度 = fiscal 2024 | 仙台工場 49,394, 名古屋工場 50,737, 大阪工場 54,109, 東京第一工場 52,370, 福岡工場 51,189 |

### 1c. Escalated on purpose: no data

| # | Question | What it shows | Expected |
|---|---|---|---|
| 10 | 平成30年度の生産数の合計は？ | 平成30年度 is fiscal 2018 and the data starts in April 2023: every sample's query comes back empty (a SUM over no rows is NULL), and an empty result gets no vote | Handed to an analyst |

On screen: the reply 「この質問は自動回答の確信度が低いため、担当者に確認します。」 and the banner **Handed to an analyst** with the reason "the sampled answers disagreed, so confidence is too low".
The agent counts an answer with no usable SQL as low confidence, so the banner's wording fits disagreement better than
a question with no data: say so if you show it. Both models escalated it in the Dec 16 test.

### 1d. The 年度 guardrail catching a confident wrong answer

Model **gpt-oss-120b**, glossary **off**:

| # | Question | Right answer (January to March 2026) | The misread (October to December 2025) |
|---|---|---|---|
| 11 | 2025年度第4四半期の大阪工場の原因別の設備停止時間（分）の合計は？ | 品質異常 160, 段取り替え 246, 設備故障 521 | 材料不足 631, 段取り替え 1,116, 設備故障 246 |

In the stored run without the glossary (`results/gpt-oss-120b-n3_t0.jsonl`), all 3 samples read Q4 as October to
December 2025 and agreed, so the vote alone would have sent the wrong answer. The guardrail saw that the SQL's dates
don't match the question's period and escalated it. On screen: the reply 「質問の期間（年度・上期・四半期など）と集計した期間が一致しない可能性があるため、担当者に確認します。」 and the banner
**Handed to an analyst** with the reason "the SQL's date range doesn't match the period the question names (年度 guardrail)". Sampling varies, so it may come out right on
the day; the console's guardrail panel shows both periods either way.

## 2. SQL to run on the database directly

### What's in it

```sql
SELECT '工場' AS テーブル, COUNT(*) AS 行数 FROM 工場
UNION ALL SELECT '製品', COUNT(*) FROM 製品
UNION ALL SELECT '設備', COUNT(*) FROM 設備
UNION ALL SELECT '生産実績', COUNT(*) FROM 生産実績
UNION ALL SELECT '停止記録', COUNT(*) FROM 停止記録;
```

工場 5, 製品 8, 設備 20, 生産実績 3,288, 停止記録 665 rows.

```sql
SELECT * FROM 工場;
SELECT * FROM 製品;
SELECT * FROM 生産実績 LIMIT 5;
SELECT MIN(生産日) AS 最初の日, MAX(生産日) AS 最後の日 FROM 生産実績;
```

### 年度 is not the calendar year

```sql
SELECT SUM(CASE WHEN p.生産日 BETWEEN '2025-04-01' AND '2026-03-31' THEN p.生産数 END) AS "2025年度",
       SUM(CASE WHEN p.生産日 BETWEEN '2025-01-01' AND '2025-12-31' THEN p.生産数 END) AS "2025年"
FROM 生産実績 p JOIN 工場 f ON p.工場ID = f.工場ID
WHERE f.工場名 = '福岡工場';
```

The 福岡工場 made 50,186 in 2025年度 and 50,087 in 2025年. Reading 年度 as the calendar year gives a number that
looks right and is wrong, which is why the guardrail checks the SQL's dates rather than the answer.

### The defect rate by plant, 2025年度

```sql
SELECT f.工場名, SUM(p.不良数) AS 不良数, SUM(p.生産数) AS 生産数,
       ROUND(100.0 * SUM(p.不良数) / SUM(p.生産数), 2) AS "不良率(%)"
FROM 生産実績 p JOIN 工場 f ON p.工場ID = f.工場ID
WHERE p.生産日 BETWEEN '2025-04-01' AND '2026-03-31'
GROUP BY f.工場名
ORDER BY "不良率(%)" DESC;
```

### Question 11's quarter, right and misread

```sql
-- right: 2025年度第4四半期 = January to March 2026
SELECT e."原因", SUM(e."停止分") FROM "停止記録" e JOIN "設備" a ON e."設備ID" = a."設備ID" JOIN "工場" s ON a."工場ID" = s."工場ID" WHERE s."工場名" = '大阪工場' AND e."停止日" BETWEEN '2026-01-01' AND '2026-03-31' GROUP BY e."原因";
-- misread: October to December 2025
SELECT e."原因", SUM(e."停止分") FROM "停止記録" e JOIN "設備" a ON e."設備ID" = a."設備ID" JOIN "工場" s ON a."工場ID" = s."工場ID" WHERE s."工場名" = '大阪工場' AND e."停止日" BETWEEN '2025-10-01' AND '2025-12-31' GROUP BY e."原因";
```

### The answer key: each question's gold SQL

The SQL each answer is checked against (questions 1 to 6 and 11: `data/factory_eval.jsonl`; 7 to 9: the Dec 16 era
test). Paste one to show the right answer next to the agent's.

```sql
-- 1. 電子部品について、2025年度の生産数の合計を出してください。  →  96,645
SELECT SUM(f."生産数") FROM "生産実績" f JOIN "製品" i ON f."製品ID" = i."製品ID" WHERE i."製品区分" = '電子部品' AND f."生産日" BETWEEN '2025-04-01' AND '2026-03-31';

-- 2. 2025年度上期の仙台工場の不良数の合計は？  →  842
SELECT SUM(f."不良数") FROM "生産実績" f JOIN "工場" s ON f."工場ID" = s."工場ID" WHERE s."工場名" = '仙台工場' AND f."生産日" BETWEEN '2025-04-01' AND '2025-09-30';

-- 3. 名古屋工場について、2024年度第2四半期の設備停止時間（分）を原因ごとに集計して。  →  品質異常 140, 材料不足 887, 段取り替え 261, 設備故障 366
SELECT e."原因", SUM(e."停止分") FROM "停止記録" e JOIN "設備" a ON e."設備ID" = a."設備ID" JOIN "工場" s ON a."工場ID" = s."工場ID" WHERE s."工場名" = '名古屋工場' AND e."停止日" BETWEEN '2024-07-01' AND '2024-09-30' GROUP BY e."原因";

-- 4. 福岡工場の2025年の生産数を合計してください。  →  50,087
SELECT SUM(f."生産数") FROM "生産実績" f JOIN "工場" s ON f."工場ID" = s."工場ID" WHERE s."工場名" = '福岡工場' AND f."生産日" BETWEEN '2025-01-01' AND '2025-12-31';

-- 5. 令和7年5月の生産数の合計は？  →  21,186
SELECT SUM("生産数") FROM "生産実績" WHERE "生産日" BETWEEN '2025-05-01' AND '2025-05-31';

-- 6. 2025年度の不良数が多い製品トップ3を多い順に。  →  電源ユニット 940, ステンレスシャフト 914, アルミ筐体 895
SELECT i."製品名", SUM(f."不良数") AS total FROM "生産実績" f JOIN "製品" i ON f."製品ID" = i."製品ID" WHERE f."生産日" BETWEEN '2025-04-01' AND '2026-03-31' GROUP BY i."製品名" ORDER BY total DESC LIMIT 3;

-- 7. 令和7年の東京第一工場の不良数の合計は？  →  812
SELECT SUM(f."不良数") FROM "生産実績" f JOIN "工場" s ON f."工場ID" = s."工場ID" WHERE s."工場名" = '東京第一工場' AND f."生産日" BETWEEN '2025-01-01' AND '2025-12-31';

-- 8. R7年度第1四半期の大阪工場の原因別の設備停止時間（分）の合計は？  →  品質異常 448, 材料不足 195, 段取り替え 476, 設備故障 712
SELECT e."原因", SUM(e."停止分") FROM "停止記録" e JOIN "設備" a ON e."設備ID" = a."設備ID" JOIN "工場" s ON a."工場ID" = s."工場ID" WHERE s."工場名" = '大阪工場' AND e."停止日" BETWEEN '2025-04-01' AND '2025-06-30' GROUP BY e."原因";

-- 9. 令和六年度の工場別の生産数の合計を教えてください。  →  仙台工場 49,394, 名古屋工場 50,737, 大阪工場 54,109, 東京第一工場 52,370, 福岡工場 51,189
SELECT s."工場名", SUM(f."生産数") FROM "生産実績" f JOIN "工場" s ON f."工場ID" = s."工場ID" WHERE f."生産日" BETWEEN '2024-04-01' AND '2025-03-31' GROUP BY s."工場名";

-- 11. 2025年度第4四半期の大阪工場の原因別の設備停止時間（分）の合計は？  →  品質異常 160, 段取り替え 246, 設備故障 521
SELECT e."原因", SUM(e."停止分") FROM "停止記録" e JOIN "設備" a ON e."設備ID" = a."設備ID" JOIN "工場" s ON a."工場ID" = s."工場ID" WHERE s."工場名" = '大阪工場' AND e."停止日" BETWEEN '2026-01-01' AND '2026-03-31' GROUP BY e."原因";
```
