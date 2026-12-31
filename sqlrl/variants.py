"""Smaller copies of each database, used to tell a right query from a lucky one.

Spider's tables are often tiny, so a wrong query can return the right rows by coincidence. A query that is really
right also matches the reference when some rows are missing.
"""
from __future__ import annotations

import random
import shutil
import sqlite3
from functools import lru_cache
from pathlib import Path

from .executor import is_ordered, run_gold, run_sql, same_result

COPIES, DROP, MAX_BYTES = 3, 0.4, 30_000_000


def folder(db_path: str) -> Path:
    db = Path(db_path)  # .../spider_data/database/NAME/NAME.sqlite
    return db.parents[3] / "variants" / db.stem


@lru_cache(maxsize=1_000)
def variants(db_path: str) -> tuple[str, ...]:
    return tuple(str(p) for p in sorted(folder(db_path).glob("*.sqlite")))


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _shrink(path: Path, rng: random.Random) -> None:
    conn = sqlite3.connect(path)
    conn.text_factory = bytes
    tables = [t.decode() for (t,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for t in tables:
        ids = [i for (i,) in conn.execute(f"SELECT rowid FROM {_q(t)}")]
        drop = [i for i in ids if rng.random() < DROP]
        if len(drop) == len(ids):
            drop = drop[1:]
        conn.executemany(f"DELETE FROM {_q(t)} WHERE rowid = ?", [(i,) for i in drop])
    # rows must not point at deleted rows, or two queries that are truly equivalent could differ
    for _ in range(5):
        before = conn.total_changes
        for t in tables:
            for fk in conn.execute(f"PRAGMA foreign_key_list({_q(t)})").fetchall():
                parent, child_col, parent_col = fk[2].decode(), fk[3].decode(), fk[4] and fk[4].decode()
                if parent_col is None:
                    keys = [r[1].decode() for r in conn.execute(f"PRAGMA table_info({_q(parent)})") if r[5]]
                    if len(keys) != 1:
                        continue
                    parent_col = keys[0]
                c, p = _q(child_col), _q(parent_col)
                conn.execute(f"DELETE FROM {_q(t)} WHERE {c} IS NOT NULL AND {c} NOT IN "
                             f"(SELECT {p} FROM {_q(parent)} WHERE {p} IS NOT NULL)")
        if conn.total_changes == before:
            break
    conn.commit()
    conn.close()


def make_variants(db_paths) -> None:
    made = 0
    for db in sorted(set(map(str, db_paths))):
        out = folder(db)
        if (out / "done").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        if Path(db).stat().st_size <= MAX_BYTES:
            for k in range(COPIES):
                copy = out / f"{k}.sqlite"
                try:
                    shutil.copyfile(db, copy)
                    _shrink(copy, random.Random(f"{Path(db).stem}-{k}"))
                    made += 1
                except sqlite3.Error as e:  # an unusual table: do without this copy
                    print(f"no copy {k} of {Path(db).stem}: {e}")
                    copy.unlink(missing_ok=True)
        (out / "done").touch()
    variants.cache_clear()
    print(f"Made {made} database copies")


def holds_up(sql: str, gold_sql: str, db_path: str) -> bool:
    """Does a query that matched on the real database also match on its smaller copies?"""
    for v in variants(str(db_path)):
        gold = run_gold(v, gold_sql)
        if not gold.ok or not gold.rows:
            continue
        pred = run_sql(v, sql)
        if not pred.ok or not same_result(pred.rows, gold.rows, is_ordered(gold_sql)):
            return False
    return True
