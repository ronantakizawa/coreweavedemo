"""Templated Japanese questions with gold SQL.

Each category targets a skill a generic model often gets wrong on Japanese business data:
  fiscal_year   年度 = April..March (not the calendar year)
  calendar_year a bare "2025年" means January..December (contrast with 年度)
  reiwa         令和N年 = 2018+N
  half_year     上期 = Apr..Sep, 下期 = Oct..Mar
  quarter       第1四半期 = Apr..Jun ... 第4四半期 = Jan..Mar of the next year
  rate          不良率 / 返品率 = SUM(bad) / SUM(qty) as a decimal
  topk          ordered top-3 with a join

enumerate_questions() lists every parameter combination once, each with a "key" that identifies
the underlying query (category + parameters). Splits are made by key, so two splits never contain
the same query worded differently (no near-duplicate leakage).

scripts/make_data.py builds the splits from it: factory -> eval (60%) and traffic (40%), logistics -> train (85%)
and val (15%), and drops any question whose gold SQL fails or returns nothing. app/console.py looks questions up by
key. The gold SQL compares dates as ISO text, as the databases store them.
"""
import random

from .db import q
from .domains import DOMAINS, FISCAL_YEARS


def fy_range(fy: int) -> tuple[str, str]:
    """First and last day of fiscal year fy: April 1 to March 31 of the next year."""
    return f"{fy}-04-01", f"{fy + 1}-03-31"


def quarter_range(fy: int, n: int) -> tuple[str, str]:
    """First and last day of quarter n of fiscal year fy; Q4 is January-March of the next calendar year."""
    return {1: (f"{fy}-04-01", f"{fy}-06-30"), 2: (f"{fy}-07-01", f"{fy}-09-30"),
            3: (f"{fy}-10-01", f"{fy}-12-31"), 4: (f"{fy + 1}-01-01", f"{fy + 1}-03-31")}[n]


def enumerate_questions(domain: str, seed: int = 0) -> list[dict]:
    """Every question of one domain, with its gold SQL.

    One row per parameter combination (fiscal year x measure x site, category or quarter...). Each row's wording is
    one of two templates, picked by a seeded RNG, so every run gives the same questions. Row fields: category, key,
    question, gold_sql, and ordered (whether row order counts when scoring: only for top-k).
    """
    d = DOMAINS[domain]
    rng = random.Random(f"{domain}-phrasing-{seed}")
    S, I, F, A, E = (q(d[k]) for k in ("site", "item", "fact", "asset", "event"))  # the quoted table names
    c = {k: q(v) for k, v in d.items() if isinstance(v, str)}  # quoted column names by role (c["date"], c["qty"]...)
    sites = [s for s, _ in d["sites"]]
    out = []

    def add(cat, key, phrasings, sql, ordered=False):
        out.append({"category": cat, "key": f"{cat}|{key}", "question": rng.choice(phrasings),
                    "gold_sql": sql, "ordered": ordered})

    # the fact table joined to sites or to items (aliases f, s, i throughout)
    fact_site = f"FROM {F} f JOIN {S} s ON f.{c['site_id']} = s.{c['site_id']}"
    fact_item = f"FROM {F} f JOIN {I} i ON f.{c['item_id']} = i.{c['item_id']}"
    metrics = [("qty", d["qty_word"]), ("bad", d["bad_word"])]  # (column role, its Japanese word)

    for fy in FISCAL_YEARS:
        lo, hi = fy_range(fy)
        # fiscal-year totals: by site, and for one item category
        for m, w in metrics:
            add("fiscal_year", f"{fy}|{m}|by_site",
                [f"{fy}年度の{d['site']}別の{w}の合計を教えてください。", f"{fy}年度、{d['site']}ごとの{w}合計は？"],
                f"SELECT s.{c['site_name']}, SUM(f.{c[m]}) {fact_site} WHERE f.{c['date']} BETWEEN '{lo}' AND '{hi}' "
                f"GROUP BY s.{c['site_name']}")
            for cat in d["cats"]:
                add("fiscal_year", f"{fy}|{m}|{cat}",
                    [f"{fy}年度の{cat}の{w}は合計でいくつ？", f"{cat}について、{fy}年度の{w}の合計を出してください。"],
                    f"SELECT SUM(f.{c[m]}) {fact_item} WHERE i.{c['item_cat']} = '{cat}' "
                    f"AND f.{c['date']} BETWEEN '{lo}' AND '{hi}'")
        for site in sites:
            # a site's rate for the year, as a decimal (小数で). * 1.0 makes SQLite divide as floats: two integers
            # would give an integer (0).
            add("rate", f"{fy}|{site}",
                [f"{fy}年度の{site}の{d['rate_word']}は？（小数で）", f"{site}の{fy}年度の{d['rate_word']}を小数で教えて。"],
                f"SELECT SUM(f.{c['bad']}) * 1.0 / SUM(f.{c['qty']}) {fact_site} WHERE s.{c['site_name']} = '{site}' "
                f"AND f.{c['date']} BETWEEN '{lo}' AND '{hi}'")
            # a site's defects (returns) for a fiscal half
            for half, (hlo, hhi) in (("上期", (f"{fy}-04-01", f"{fy}-09-30")),
                                     ("下期", (f"{fy}-10-01", f"{fy + 1}-03-31"))):
                add("half_year", f"{fy}|{half}|{site}",
                    [f"{fy}年度{half}の{site}の{d['bad_word']}の合計は？", f"{site}の{fy}年度{half}における{d['bad_word']}合計を教えてください。"],
                    f"SELECT SUM(f.{c['bad']}) {fact_site} WHERE s.{c['site_name']} = '{site}' "
                    f"AND f.{c['date']} BETWEEN '{hlo}' AND '{hhi}'")
            # a site's stoppage (delay) minutes in a fiscal quarter, by cause: events join assets join sites
            for qn in (1, 2, 3, 4):
                qlo, qhi = quarter_range(fy, qn)
                add("quarter", f"{fy}|Q{qn}|{site}",
                    [f"{fy}年度第{qn}四半期の{site}の{d['cause_word']}別の{d['minutes_word']}の合計は？",
                     f"{site}について、{fy}年度第{qn}四半期の{d['minutes_word']}を{d['cause_word']}ごとに集計して。"],
                    f"SELECT e.{c['cause']}, SUM(e.{c['minutes']}) FROM {E} e JOIN {A} a ON e.{c['asset_id']} = a.{c['asset_id']} "
                    f"JOIN {S} s ON a.{c['site_id']} = s.{c['site_id']} WHERE s.{c['site_name']} = '{site}' "
                    f"AND e.{c['event_date']} BETWEEN '{qlo}' AND '{qhi}' GROUP BY e.{c['cause']}")
        # the top 3 items of the year, in order: the one category where row order is scored
        for m, w in metrics:
            add("topk", f"{fy}|{m}",
                [f"{fy}年度に{w}が最も多かった{d['item']}の上位3件を、多い順に{d['item_name']}で教えてください。",
                 f"{fy}年度の{w}が多い{d['item']}トップ3を多い順に。"],
                f"SELECT i.{c['item_name']}, SUM(f.{c[m]}) AS total {fact_item} "
                f"WHERE f.{c['date']} BETWEEN '{lo}' AND '{hi}' GROUP BY i.{c['item_name']} ORDER BY total DESC LIMIT 3",
                ordered=True)

    # A bare 「YYYY年」 is January-December, the contrast with 年度. 2024 and 2025 are the full calendar years in the
    # data.
    for y in (2024, 2025):
        for m, w in metrics:
            add("calendar_year", f"{y}|{m}|all", [f"{y}年の{w}の合計はいくつですか？", f"{y}年（1月〜12月）の{w}合計は？"],
                f"SELECT SUM({c[m]}) FROM {F} WHERE {c['date']} BETWEEN '{y}-01-01' AND '{y}-12-31'")
            for site in sites:
                add("calendar_year", f"{y}|{m}|{site}", [f"{y}年の{site}の{w}の合計は？", f"{site}の{y}年の{w}を合計してください。"],
                    f"SELECT SUM(f.{c[m]}) {fact_site} WHERE s.{c['site_name']} = '{site}' "
                    f"AND f.{c['date']} BETWEEN '{y}-01-01' AND '{y}-12-31'")

    for n in (5, 6, 7, 8):  # 令和5年 = 2023 ... 令和8年 = 2026
        cy = 2018 + n
        for mon in range(1, 13):
            if not ("2023-04" <= f"{cy}-{mon:02d}" <= "2026-03"):  # only months inside the data
                continue
            # Day 31 ends every month: the dates are ISO text, so each day of the month sorts at or before -31.
            add("reiwa", f"{n}|{mon}", [f"令和{n}年{mon}月の{d['qty_word']}の合計は？", f"令和{n}年{mon}月、{d['qty_word']}は全体でいくつ？"],
                f"SELECT SUM({c['qty']}) FROM {F} WHERE {c['date']} BETWEEN '{cy}-{mon:02d}-01' AND '{cy}-{mon:02d}-31'")
    return out


def split_by_key(rows: list[dict], fractions: dict[str, float], seed: int = 0) -> dict[str, list[dict]]:
    """Stratified by category; each key lands in exactly one split.

    enumerate_questions gives each key one row, so splitting rows splits keys. Within each category the rows are
    shuffled (seeded) and cut by the fractions; the last split takes the rest, so rounding never drops a row.
    """
    rng = random.Random(seed)
    out = {name: [] for name in fractions}
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    for cat_rows in by_cat.values():
        rng.shuffle(cat_rows)
        start = 0
        names = list(fractions)
        for j, name in enumerate(names):
            end = len(cat_rows) if j == len(names) - 1 else start + round(fractions[name] * len(cat_rows))
            out[name].extend(cat_rows[start:end])
            start = end
    return out
