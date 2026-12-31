"""Part-by-part credit: aim the push against a wrong query at the parts that are wrong.

GRPO pushes every word of a wrong answer down equally, including the parts that were right. Here the same total push
is moved onto the wrong parts.

What makes this hard to game: it never decides whether an answer is good. That stays with binary execution accuracy.
Right answers are untouched, no part of a wrong answer is ever pushed up, and the total push against a wrong answer is
never larger than in plain GRPO. If the wrong part cannot be found (the query does not parse, or something is only
missing), the push is spread evenly, exactly as in plain GRPO, so confusing the parser gains nothing.
"""
from __future__ import annotations

from collections import Counter

from .prompts import extract_sql
from .rewards import located_pieces

FLOOR = 0.25  # right parts of a wrong answer still get some push, in case a part was judged wrongly
CAP = 4.0     # the most that one word's push can grow


def wrong_places(sql: str, references: list[str], db_path: str) -> set[int]:
    """Characters of the parts that do not appear in the closest right query."""
    mine = located_pieces(sql, db_path)
    if not mine:
        return set()
    have = Counter(k for k, _ in mine)
    best, best_score = None, 0.0
    for ref in dict.fromkeys(references):
        want = Counter(k for k, _ in located_pieces(ref, db_path))
        score = 2 * sum((have & want).values()) / max(1, sum(have.values()) + sum(want.values()))
        if score > best_score:
            best, best_score = want, score
    if best is None:
        return set()
    left, places = Counter(best), set()
    for key, place in mine:
        if left[key] > 0:
            left[key] -= 1
        else:
            places |= place
    return places


def weights(tokens: list[str], text: str, references: list[str], db_path: str) -> list[float]:
    """How much of the push each token gets. The average is 1, or less when the cap applies."""
    even = [1.0] * len(tokens)
    sql = extract_sql(text)
    start = text.rfind(sql) if sql else -1
    if start < 0 or "".join(tokens)[: len(text)] != text:
        return even
    places = {start + i for i in wrong_places(sql, references, db_path)}
    blamed, at = [], 0
    for token in tokens:
        blamed.append(any(i in places for i in range(at, at + len(token)) if i < len(text) and not text[i].isspace()))
        at += len(token)
    n, k = len(tokens), sum(blamed)
    if not k:
        return even
    high = min(CAP, (n - FLOOR * (n - k)) / k)
    return [high if b else FLOOR for b in blamed]
