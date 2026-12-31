"""Rewards for GRPO. Comparing them is the main experiment of this project.

binary: 1 if the query returns the right rows, otherwise 0
shaped: the same 1 for a correct answer, and up to 0.4 for a wrong one:
        0.3 x reading the right tables and columns, which a query that crashes can still earn
        0.1 x returning the right output columns, scaled by the first part so that lucky guesses earn nothing
        The weights follow the mistakes: after binary GRPO, about 60% of wrong answers read the wrong tables or
        columns, and only 7% returned the wrong number of output columns.
        Nothing for merely running: binary GRPO already improved that without improving accuracy much.
        It tied with binary: most wrong answers scored about the same, so it rarely told them apart.
near:   counts the mistakes against the reference query, piece by piece (columns, tables, joins, filters, grouping...)
        wrong: 0.4 for one mistake, halved for every further one, times the share of pieces that are right
        right: 1
"""
from __future__ import annotations

import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import sqlglot
from sqlglot import exp

from .executor import column_overlap, is_ordered, run_gold, run_sql, same_result
from .prompts import extract_sql

W_SCHEMA, W_COLUMNS = 0.3, 0.1  # must stay well below 1, or partial credit beats being right
W_NEAR = 0.4


def tables_in(sql: str) -> set[str]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return set()
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    return {t.name.lower() for t in tree.find_all(exp.Table)} - ctes


@lru_cache(maxsize=1_000)
def db_columns(db_path: str) -> dict[str, frozenset]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    try:
        tables = [t for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t.lower(): frozenset(c.lower() for (c,) in conn.execute("SELECT name FROM pragma_table_info(?)", (t,)))
                for t in tables}
    finally:
        conn.close()


def schema_used(sql: str, db_path: str) -> set:
    """The tables a query reads and the (table, column) pairs it uses, worked out without running it.

    A real column taken from the wrong table gives a pair the reference query does not have.
    """
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return set()
    schema, tables = db_columns(str(db_path)), tables_in(sql)
    names = {a.alias.lower() for a in tree.find_all(exp.Alias)}
    used = {(t,) for t in tables}
    sources = {}  # for each SELECT: alias -> table
    for t in tree.find_all(exp.Table):
        sources.setdefault(id(t.parent_select), {})[t.alias_or_name.lower()] = t.name.lower()
    derived = {s.alias.lower() for s in tree.find_all(exp.Subquery) if s.alias}
    for c in tree.find_all(exp.Column):
        name, owner = c.name.lower(), c.table.lower()
        scopes, s = [], c.parent_select
        while s is not None:
            scopes.append(sources.get(id(s), {}))
            s = s.parent_select
        if owner:
            table = next((x[owner] for x in scopes if owner in x), "?")
            if owner in derived or (table != "?" and table not in tables):
                continue  # from a subquery or CTE, whose own columns are counted where they are read
        else:
            table = next((t for x in scopes for t in x.values() if name in schema.get(t, ())), "?")
            if table == "?" and (name in names or c.this.quoted):
                continue  # an output alias, or a "string" in double quotes
        used.add((table, name))
    return used


def _resolved(tree, db_path: str):
    """A copy of the query with every column written as table.column, so that alias names do not matter."""
    schema = db_columns(db_path)
    tree = tree.copy()
    sources = {}
    for t in tree.find_all(exp.Table):
        sources.setdefault(id(t.parent_select), {})[t.alias_or_name.lower()] = t.name.lower()
    for c in list(tree.find_all(exp.Column)):
        name, owner, new = c.name.lower(), c.table.lower(), None
        scopes, s = [], c.parent_select
        while s is not None:
            scopes.append(sources.get(id(s), {}))
            s = s.parent_select
        if owner:
            table = next((x[owner] for x in scopes if owner in x), owner)
        else:
            table = next((t for x in scopes for t in x.values() if name in schema.get(t, ())), "")
            if not table and c.this.quoted:  # a "string" in double quotes
                new = exp.Literal.string(c.name)
        if new is None:
            new = exp.column(name, table=table or None)
        spans = _spans(c)
        if spans:  # remember where it stood in the text
            new.meta.update(start=min(a for a, _ in spans), end=max(b for _, b in spans))
        c.replace(new)
    return tree


def _text_of(node) -> str:
    node = node.copy()
    if isinstance(node, exp.Alias):
        node = node.this
    if isinstance(node, (exp.EQ, exp.NEQ)):
        sides = sorted((_text_of(node.this), _text_of(node.expression)))
        return f"{type(node).__name__}({', '.join(sides)})"
    # a subquery's own pieces are counted separately
    for sub in list(node.find_all(exp.Select)):
        if sub is not node and sub.parent is not None:
            sub.replace(exp.Var(this="SUBQUERY"))
    return node.sql(dialect="sqlite", normalize=True, comments=False)


def _spans(node) -> list[tuple[int, int]]:
    return [(n.meta["start"], n.meta["end"]) for n in node.walk() if "start" in n.meta]


def _place(node) -> set:
    """Character positions a piece covers in the query text, without any subquery inside it."""
    spans = _spans(node)
    if not spans:
        return set()
    place = set(range(min(a for a, _ in spans), max(b for _, b in spans) + 1))
    for sub in node.find_all(exp.Select):
        if sub is not node and (inner := _spans(sub)):
            place -= set(range(min(a for a, _ in inner), max(b for _, b in inner) + 1))
    return place


def located_pieces(sql: str, db_path: str) -> list[tuple[tuple, set]]:
    """The parts of a query and where each one stands: tables, output columns, conditions, grouping, sorting, limits."""
    try:
        tree = _resolved(sqlglot.parse_one(sql, read="sqlite"), str(db_path))
        out = [(("table", n.name.lower()), n) for n in tree.find_all(exp.Table)]
        for kind in (exp.Union, exp.Except, exp.Intersect):
            out += [(("set", kind.__name__), None) for _ in tree.find_all(kind)]
        for s in tree.find_all(exp.Select):
            out += [(("select", _text_of(e)), e) for e in s.expressions]
            if s.args.get("distinct"):
                out.append((("distinct", ""), None))
            conditions = [j.args["on"] for j in s.args.get("joins") or [] if j.args.get("on")]
            conditions += [s.args[c].this for c in ("where", "having") if s.args.get(c)]
            out += [(("condition", _text_of(e)), e) for c in conditions for e in _split(c)]
            if s.args.get("group"):
                out += [(("group", _text_of(e)), e) for e in s.args["group"].expressions]
        out += [(("order", _text_of(o.this) + (" desc" if o.args.get("desc") else "")), o) for o in tree.find_all(exp.Ordered)]
        out += [(("limit", _text_of(n.expression)), n) for n in tree.find_all(exp.Limit)]
        return [(key, _place(n) if n is not None else set()) for key, n in out]
    except Exception:
        return []


def pieces(sql: str, db_path: str) -> Counter:
    return Counter(key for key, _ in located_pieces(sql, db_path))


def _split(condition) -> list:
    return list(condition.flatten()) if isinstance(condition, exp.And) else [condition]


def nearness(sql: str, gold_sql: str, db_path: str) -> float:
    """1 for a single mistake in an otherwise right query, halved for every further mistake."""
    a, b = pieces(sql, db_path), _gold_pieces(gold_sql, str(db_path))
    shared, size = sum((a & b).values()), sum(a.values()) + sum(b.values())
    if not shared:
        return 0.0
    mistakes = max(sum(a.values()), sum(b.values())) - shared  # swapping one piece for another counts once
    return (2 * shared / size) * 0.5 ** max(0, mistakes - 1)


@lru_cache(maxsize=20_000)
def _gold_pieces(sql: str, db_path: str) -> Counter:
    return pieces(sql, db_path)


def f1(a: set, b: set) -> float:
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def score(text: str, db_path: str, gold_sql: str) -> dict:
    return dict(_score(extract_sql(text), str(db_path), gold_sql))


@lru_cache(maxsize=50_000)  # samples repeat the same query often
def _score(sql: str, db_path: str, gold_sql: str) -> dict:
    out = {"sql": sql, "correct": 0.0, "runs": 0.0, "tables": 0.0, "schema": 0.0, "columns": 0.0, "near": 0.0, "error": None}
    gold = run_gold(str(db_path), gold_sql)
    pred = run_sql(db_path, sql)
    out["schema"] = f1(schema_used(sql, db_path), schema_used(gold_sql, db_path))
    out["near"] = nearness(sql, gold_sql, db_path)
    if not pred.ok or not gold.ok:
        out["error"] = pred.error or f"gold failed: {gold.error}"
        return out
    out["runs"] = 1.0
    a, b = tables_in(sql), tables_in(gold_sql)
    out["tables"] = len(a & b) / len(a | b) if a | b else 0.0
    out["columns"] = column_overlap(pred.rows, gold.rows)
    out["correct"] = float(same_result(pred.rows, gold.rows, is_ordered(gold_sql)))
    return out


def binary(s: dict) -> float:
    return s["correct"]


def shaped(s: dict) -> float:
    if s["correct"]:
        return 1.0
    # columns count only as far as the right data was read: otherwise SELECT 1 earns credit by matching a count of 1
    return s["schema"] * (W_SCHEMA + W_COLUMNS * s["columns"])


def near(s: dict) -> float:
    if s["correct"]:
        return 1.0
    return W_NEAR * s["near"]


def _text(completion) -> str:
    return completion if isinstance(completion, str) else completion[-1]["content"]


REWARDS = {"binary": binary, "shaped": shaped, "near": near}


def make_reward(kind: str):
    """Reward function in the form TRL's GRPOTrainer expects."""
    combine = REWARDS[kind]
    pool = ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2))

    def reward(completions, db_path, gold_sql, log_metric=None, **_):
        scores = list(pool.map(score, map(_text, completions), db_path, gold_sql))
        if log_metric:  # log true accuracy next to the reward: if they part ways, it is reward hacking
            for key in ("correct", "runs", "schema", "columns", "near"):
                log_metric(f"sql/{key}", sum(s[key] for s in scores) / len(scores))
        return [combine(s) for s in scores]

    reward.__name__ = f"{kind}_reward"
    return reward
