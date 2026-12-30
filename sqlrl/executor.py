"""Run model-written SQL safely and compare its rows with the reference answer."""
from __future__ import annotations

import itertools
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MAX_ROWS = 20_000
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


@dataclass(frozen=True)
class Result:
    rows: tuple | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _authorize(action, *_):
    # SELECT only: no writes, no ATTACH, no PRAGMA
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def run_sql(db_path: str | Path, sql: str, timeout_s: float = 3.0) -> Result:
    """Execute one read-only query with a time limit, a row limit and a value-size limit."""
    if not sql or not sql.strip():
        return Result(error="empty query")
    conn = None
    try:
        conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro&immutable=1", uri=True, check_same_thread=False)
        conn.text_factory = lambda b: b.decode("utf-8", errors="ignore")
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 5_000_000)
        conn.set_authorizer(_authorize)
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        rows = conn.execute(sql).fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            return Result(error="too many rows")
        return Result(rows=tuple(rows))
    except Exception as e:  # sqlite raises several unrelated types on bad SQL
        return Result(error=f"{type(e).__name__}: {e}"[:200])
    finally:
        if conn is not None:
            conn.close()


@lru_cache(maxsize=20_000)
def run_gold(db_path: str, sql: str) -> Result:
    return run_sql(db_path, sql, timeout_s=20.0)


def _cell(value):
    if isinstance(value, float):
        return round(value, 4)
    return value


def _clean(rows) -> list[tuple]:
    return [tuple(_cell(v) for v in row) for row in rows]


def same_result(pred_rows, gold_rows, ordered: bool) -> bool:
    """Equal rows, in any column order. Row order counts only when the gold query sorts."""
    pred, gold = _clean(pred_rows), _clean(gold_rows)
    if len(pred) != len(gold):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if len(pred[0]) != width:
        return False

    def matches(rows):
        return rows == gold if ordered else Counter(rows) == Counter(gold)

    if matches(pred):
        return True
    # try column permutations, using column contents to discard impossible ones
    gold_cols = [Counter(r[j] for r in gold) for j in range(width)]
    pred_cols = [Counter(r[i] for r in pred) for i in range(width)]
    options = [[i for i in range(width) if pred_cols[i] == gold_cols[j]] for j in range(width)]
    if not all(options):
        return False
    for perm in itertools.islice(itertools.product(*options), 5_000):
        if len(set(perm)) == width and matches([tuple(r[i] for i in perm) for r in pred]):
            return True
    return False


def row_overlap(pred_rows, gold_rows) -> float:
    """F1 between the two row multisets, used only for partial credit."""
    pred, gold = Counter(_clean(pred_rows)), Counter(_clean(gold_rows))
    if not pred or not gold:
        return 0.0
    shared = sum((pred & gold).values())
    return 2 * shared / (sum(pred.values()) + sum(gold.values()))


def is_ordered(gold_sql: str) -> bool:
    # an ORDER BY inside a subquery does not fix the order of the final rows
    tail = gold_sql.lower().rsplit(")", 1)[-1]
    return "order by" in tail


def is_correct(db_path, pred_sql: str, gold_sql: str) -> bool:
    gold = run_gold(str(db_path), gold_sql)
    pred = run_sql(db_path, pred_sql)
    return gold.ok and pred.ok and same_result(pred.rows, gold.rows, is_ordered(gold_sql))
