"""Two rewards for GRPO. Comparing them is the main experiment of this project.

binary: 1 if the query returns the right rows, otherwise 0
shaped: the same 1 for a correct answer, plus up to 0.4 for getting partway there
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import sqlglot
from sqlglot import exp

from .executor import is_ordered, row_overlap, run_gold, run_sql, same_result
from .prompts import extract_sql

W_RUNS, W_TABLES, W_ROWS = 0.1, 0.1, 0.2  # must stay well below 1, or partial credit beats being right


def tables_in(sql: str) -> set[str]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return set()
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    return {t.name.lower() for t in tree.find_all(exp.Table)} - ctes


def score(text: str, db_path: str, gold_sql: str) -> dict:
    sql = extract_sql(text)
    out = {"sql": sql, "correct": 0.0, "runs": 0.0, "tables": 0.0, "rows": 0.0, "error": None}
    gold = run_gold(str(db_path), gold_sql)
    pred = run_sql(db_path, sql)
    if not pred.ok or not gold.ok:
        out["error"] = pred.error or f"gold failed: {gold.error}"
        return out
    out["runs"] = 1.0
    a, b = tables_in(sql), tables_in(gold_sql)
    out["tables"] = len(a & b) / len(a | b) if a | b else 0.0
    out["rows"] = row_overlap(pred.rows, gold.rows)
    out["correct"] = float(same_result(pred.rows, gold.rows, is_ordered(gold_sql)))
    return out


def binary(s: dict) -> float:
    return s["correct"]


def shaped(s: dict) -> float:
    if s["correct"]:
        return 1.0
    return W_RUNS * s["runs"] + W_TABLES * s["tables"] + W_ROWS * s["rows"]


def _text(completion) -> str:
    return completion if isinstance(completion, str) else completion[-1]["content"]


def make_reward(kind: str):
    """Reward function in the form TRL's GRPOTrainer expects."""
    combine = {"binary": binary, "shaped": shaped}[kind]
    pool = ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2))

    def reward(completions, db_path, gold_sql, log_metric=None, **_):
        scores = list(pool.map(score, map(_text, completions), db_path, gold_sql))
        if log_metric:  # log true accuracy next to the reward: if they part ways, it is reward hacking
            for key in ("correct", "runs", "tables", "rows"):
                log_metric(f"sql/{key}", sum(s[key] for s in scores) / len(scores))
        return [combine(s) for s in scores]

    reward.__name__ = f"{kind}_reward"
    return reward
