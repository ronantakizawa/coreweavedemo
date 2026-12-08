"""Build the synthetic SQLite databases (deterministic for a given seed)."""
import datetime as dt
import random
import sqlite3
from pathlib import Path

from .domains import DOMAINS, END_DATE, START_DATE


def q(name: str) -> str:
    """Quote an identifier for SQLite (Japanese names need double quotes)."""
    return '"' + name.replace('"', '""') + '"'


def build_db(domain: str, path: Path, seed: int = 7) -> Path:
    d = DOMAINS[domain]
    rng = random.Random(f"{domain}-{seed}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    c = con.cursor()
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

    sites = [(i + 1, n, r) for i, (n, r) in enumerate(d["sites"])]
    c.executemany(f"INSERT INTO {q(d['site'])} VALUES (?,?,?)", sites)
    items = [(i + 1, n, d["cats"][i * len(d["cats"]) // len(d["items"])]) for i, n in enumerate(d["items"])]
    c.executemany(f"INSERT INTO {q(d['item'])} VALUES (?,?,?)", items)
    assets, aid = [], 1
    for s in sites:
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
            bad = max(0, int(rng.gauss(qty * (0.01 + 0.006 * site), 2)))
            facts.append((fid, site, item, day.isoformat(), qty, bad))
            fid += 1
        if rng.random() < 0.6:
            a = rng.choice(assets)[0]
            events.append((eid, a, day.isoformat(), rng.randint(5, 240), rng.choice(d["causes"])))
            eid += 1
        day += dt.timedelta(days=1)
    c.executemany(f"INSERT INTO {q(d['fact'])} VALUES (?,?,?,?,?,?)", facts)
    c.executemany(f"INSERT INTO {q(d['event'])} VALUES (?,?,?,?,?)", events)
    con.commit()
    con.close()
    return path
