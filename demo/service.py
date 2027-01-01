"""What the demo does with a question, kept apart from Modal and the web server so it can be tested anywhere."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from sqlrl.executor import run_sql
from sqlrl.prompts import build_messages, extract_sql
from sqlrl.rewards import schema_used

MAX_QUESTION, SHOW_ROWS, MORE_TRIES = 300, 50, 8

# All five belong to the test set: the model never trained on them.
DATABASES = {
    "concert_singer": ("Concerts and singers", [
        "Which stadium has hosted the most concerts?",
        "What is the average age of singers from France?",
        "List the singers who have never performed in a concert."]),
    "world_1": ("Countries and languages", [
        "Which five countries have the largest population?",
        "How many countries speak French?",
        "What is the average life expectancy on each continent?"]),
    "car_1": ("Cars and their makers", [
        "Which car maker has the most models?",
        "What is the average horsepower of cars made in each year?",
        "Which countries have more than three car makers?"]),
    "pets_1": ("Students and their pets", [
        "How many students have a dog?",
        "What is the average weight of each type of pet?",
        "What are the first names of students who do not have any pets?"]),
    "dog_kennels": ("A dog kennel", [
        "Which owner has the most dogs?",
        "What is the average cost of each type of treatment?",
        "What are the names of dogs that have not had any treatment?"]),
}


def db_file(data: str | Path, name: str) -> str:
    if name not in DATABASES:  # never build a path from text a visitor sent
        raise KeyError(name)
    return str(Path(data) / "spider_data" / "database" / name / f"{name}.sqlite")


def describe(data: str | Path, name: str) -> dict:
    conn = sqlite3.connect(f"file:{db_file(data, name)}?mode=ro&immutable=1", uri=True)
    try:
        tables = []
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
            quoted = '"' + table.replace('"', '""') + '"'
            links = {r[3].lower(): r[2] for r in conn.execute(f"PRAGMA foreign_key_list({quoted})")}
            tables.append({"name": table, "rows": conn.execute(f"SELECT count(*) FROM {quoted}").fetchone()[0],
                           "columns": [{"name": c[1], "key": bool(c[5]), "link": links.get(c[1].lower())}
                                       for c in conn.execute(f"PRAGMA table_info({quoted})")]})
        title, questions = DATABASES[name]
        return {"name": name, "title": title, "questions": questions, "tables": tables}
    finally:
        conn.close()


def _cell(value):
    return value if value is None or isinstance(value, (int, float, str)) else str(value)


def answer(question: str, db_path: str, generate) -> dict:
    """generate(messages, n, temperature) returns n answers from the model."""
    from scripts.vote import pick

    messages, began = build_messages(question, db_path), time.perf_counter()
    first = generate(messages, 1, 0.0)[0]
    text, tried, attempt = first, 1, run_sql(db_path, extract_sql(first))
    if not (attempt.ok and attempt.rows):  # the same rule as `fix` in scripts/vote.py
        text = pick(first, generate(messages, MORE_TRIES, 1.0), db_path)["fix"]
        tried += MORE_TRIES
    sql = extract_sql(text)
    seconds, result = time.perf_counter() - began, run_sql(db_path, sql)
    rows = result.rows or ()
    return {"sql": sql, "error": result.error, "columns": list(result.columns),
            "rows": [[_cell(v) for v in row] for row in rows[:SHOW_ROWS]], "total": len(rows),
            "read": sorted([list(x) for x in schema_used(sql, db_path)]), "seconds": round(seconds, 2), "tried": tried,
            "first": None if sql == extract_sql(first) else {"sql": extract_sql(first), "error": attempt.error}}
