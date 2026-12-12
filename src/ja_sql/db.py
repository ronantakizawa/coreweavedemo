"""Build the synthetic SQLite databases (deterministic for a given seed).

Both domains share one schema; domains.DOMAINS supplies the Japanese table and column names, so the same code builds
the factory and the logistics database. Five tables: sites, items, a daily fact table (quantity and defects, or
shipments and returns), assets at each site, and stoppage or delay events of an asset. scripts/make_data.py builds
both, then checks every gold query against them.
"""
import datetime as dt
import random
import sqlite3
from pathlib import Path

from .domains import DOMAINS, END_DATE, START_DATE


def q(name: str) -> str:
    """Quote an identifier for SQLite: wrap it in double quotes and double any double quote inside.

    SQLite accepts unquoted Japanese names; quotes are needed only for a name that has a space or a symbol (such as -),
    starts with a digit, or is a keyword. Quoting every name is simply safe, and it is the style the agent's system
    prompt asks for.
    """
    return '"' + name.replace('"', '""') + '"'


def build_db(domain: str, path: Path, seed: int = 7) -> Path:
    """Create the domain's database at path, replacing any existing file, and fill it with random data.

    The data covers domains.START_DATE to END_DATE. The same domain and seed always give the same rows, so the gold
    answers stay valid when the databases are rebuilt.
    """
    d = DOMAINS[domain]
    # a string seed goes through SHA-512, not hash(), so the stream is the same in every process
    rng = random.Random(f"{domain}-{seed}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    c = con.cursor()
    # The schema. Dates are ISO text ('2025-04-01'), so comparing them as strings orders them as dates.
    c.execute(f"CREATE TABLE {q(d['site'])} ({q(d['site_id'])} INTEGER PRIMARY KEY, "
              f"{q(d['site_name'])} TEXT NOT NULL, {q(d['region'])} TEXT NOT NULL)")
    c.execute(f"CREATE TABLE {q(d['item'])} ({q(d['item_id'])} INTEGER PRIMARY KEY, "
              f"{q(d['item_name'])} TEXT NOT NULL, {q(d['item_cat'])} TEXT NOT NULL)")
    c.execute(f"CREATE TABLE {q(d['fact'])} ({q(d['fact_id'])} INTEGER PRIMARY KEY, "
              f"{q(d['site_id'])} INTEGER NOT NULL REFERENCES {q(d['site'])}, "
              f"{q(d['item_id'])} INTEGER NOT NULL REFERENCES {q(d['item'])}, "
              f"{q(d['date'])} TEXT NOT NULL, {q(d['qty'])} INTEGER NOT NULL, {q(d['bad'])} INTEGER NOT NULL)")
    c.execute(f"CREATE TABLE {q(d['asset'])} ({q(d['asset_id'])} INTEGER PRIMARY KEY, "
              f"{q(d['site_id'])} INTEGER NOT NULL REFERENCES {q(d['site'])}, {q(d['asset_name'])} TEXT NOT NULL)")
    c.execute(f"CREATE TABLE {q(d['event'])} ({q(d['event_id'])} INTEGER PRIMARY KEY, "
              f"{q(d['asset_id'])} INTEGER NOT NULL REFERENCES {q(d['asset'])}, "
              f"{q(d['event_date'])} TEXT NOT NULL, {q(d['minutes'])} INTEGER NOT NULL, {q(d['cause'])} TEXT NOT NULL)")

    sites = [(i + 1, n, r) for i, (n, r) in enumerate(d["sites"])]  # (id, name, region), ids from 1
    c.executemany(f"INSERT INTO {q(d['site'])} VALUES (?,?,?)", sites)
    # Categories go to items in consecutive blocks by list position, not by meaning: with 8 items and 3 categories,
    # 3 + 3 + 2 (so 金属フレーム falls in 樹脂部品).
    items = [(i + 1, n, d["cats"][i * len(d["cats"]) // len(d["items"])]) for i, n in enumerate(d["items"])]
    c.executemany(f"INSERT INTO {q(d['item'])} VALUES (?,?,?)", items)
    assets, aid = [], 1
    for s in sites:  # every site has one of each asset
        for name in d["assets"]:
            assets.append((aid, s[0], name))
            aid += 1
    c.executemany(f"INSERT INTO {q(d['asset'])} VALUES (?,?,?)", assets)

    day = dt.date.fromisoformat(START_DATE)
    end = dt.date.fromisoformat(END_DATE)
    facts, events, fid, eid = [], [], 1, 1
    while day <= end:
        for _ in range(3):  # three records per day
            site = rng.choice(sites)[0]
            item = rng.choice(items)[0]
            qty = rng.randint(80, 400)
            # defects scatter (sd 2) around qty x (1% + 0.6% x site id): the rate grows from about 1.6% at site 1 to
            # 4% at site 5, so each site has its own rate
            bad = max(0, int(rng.gauss(qty * (0.01 + 0.006 * site), 2)))
            facts.append((fid, site, item, day.isoformat(), qty, bad))
            fid += 1
        if rng.random() < 0.6:  # on about 60% of days, one stoppage (delay) of a random asset: 5-240 minutes
            a = rng.choice(assets)[0]
            events.append((eid, a, day.isoformat(), rng.randint(5, 240), rng.choice(d["causes"])))
            eid += 1
        day += dt.timedelta(days=1)
    c.executemany(f"INSERT INTO {q(d['fact'])} VALUES (?,?,?,?,?,?)", facts)
    c.executemany(f"INSERT INTO {q(d['event'])} VALUES (?,?,?,?,?)", events)
    con.commit()
    con.close()
    return path
