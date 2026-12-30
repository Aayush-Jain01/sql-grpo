from __future__ import annotations

import re
import sqlite3
from functools import lru_cache

SYSTEM = (
    "You translate questions into SQLite queries. "
    "Use only the tables and columns in the schema. "
    "Reply with one query in a ```sql code block and nothing else."
)
_BLOCK = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@lru_cache(maxsize=2_000)
def schema_text(db_path: str) -> str:
    """Compact schema: one line per table, with keys marked."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    lines = []
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
    for (table,) in tables:
        quoted = table.replace('"', '""')
        fks = {r[3].lower(): (r[2], r[4]) for r in conn.execute(f'PRAGMA foreign_key_list("{quoted}")')}
        cols = []
        for _, name, ctype, _, _, pk in conn.execute(f'PRAGMA table_info("{quoted}")'):
            text = f"{name} {ctype or 'TEXT'}".strip()
            if pk:
                text += " PRIMARY KEY"
            if name.lower() in fks:
                ref_table, ref_col = fks[name.lower()]
                text += f" REFERENCES {ref_table}({ref_col or name})"
            cols.append(text)
        lines.append(f"{table}({', '.join(cols)})")
    conn.close()
    return "\n".join(lines)


def build_messages(question: str, db_path: str) -> list[dict]:
    user = f"Schema:\n{schema_text(str(db_path))}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def format_answer(sql: str) -> str:
    return f"```sql\n{sql.strip().rstrip(';')}\n```"


def extract_sql(text: str) -> str:
    """Take the last closed code block; fall back to text that already looks like a query."""
    blocks = _BLOCK.findall(text)
    if blocks:
        return blocks[-1].strip().rstrip(";").strip()
    text = text.strip().rstrip(";").strip()
    return text if re.match(r"(select|with)\b", text, re.IGNORECASE) else ""
