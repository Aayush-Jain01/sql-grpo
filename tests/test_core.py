import hashlib
import time
from pathlib import Path

import pytest

from scripts.report import paired
from sqlrl.data import for_grpo, for_sft, load_split, only_hard, sample
from sqlrl.executor import column_overlap, is_correct, is_ordered, run_sql, same_result
from sqlrl.prompts import extract_sql, format_answer, schema_text
from sqlrl.rewards import make_reward, schema_used, score, shaped, tables_in


@pytest.mark.parametrize("sql", [
    "DROP TABLE customer", "DELETE FROM customer", "INSERT INTO customer VALUES (9,'x','y')",
    "ATTACH DATABASE '/tmp/evil.db' AS e", "PRAGMA table_info(customer)", "SELECT 1; DROP TABLE customer", "", "nonsense",
])
def test_unsafe_or_broken_sql_is_an_error(db, sql):
    before = hashlib.md5(Path(db).read_bytes()).hexdigest()
    assert not run_sql(db, sql).ok
    assert hashlib.md5(Path(db).read_bytes()).hexdigest() == before
    assert not Path("/tmp/evil.db").exists()


def test_runaway_query_is_stopped(db):
    start = time.monotonic()
    r = run_sql(db, "WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t) SELECT count(*) FROM t", timeout_s=0.5)
    assert not r.ok and time.monotonic() - start < 3


def test_huge_value_and_too_many_rows_are_refused(db):
    assert not run_sql(db, "SELECT length(randomblob(900000000))").ok
    assert not run_sql(db, "WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t LIMIT 30000) SELECT x FROM t").ok


def test_comparison_rules():
    assert same_result([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=False)
    assert not same_result([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert same_result([("a", 1), ("b", 2)], [(1, "a"), (2, "b")], ordered=False)       # columns swapped
    assert not same_result([("a", 2), ("b", 1)], [(1, "a"), (2, "b")], ordered=False)   # rows mixed up
    assert not same_result([(1,), (1,)], [(1,)], ordered=False)                          # duplicates count
    assert same_result([(0.1 + 0.2,)], [(0.3,)], ordered=False)
    assert is_ordered("SELECT a FROM t ORDER BY a")
    assert not is_ordered("SELECT a FROM t WHERE b IN (SELECT b FROM u ORDER BY b LIMIT 1)")


def test_equivalent_query_is_correct(db):
    assert is_correct(db, "SELECT COUNT(id) FROM customer", "SELECT count(*) FROM customer")
    assert not is_correct(db, "SELECT count(*) FROM orders WHERE amount > 6", "SELECT count(*) FROM customer")


def test_extract_sql():
    assert extract_sql("Sure!\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("SELECT 1") == "SELECT 1"
    assert extract_sql("```sql\nSELECT 1") == ""        # cut off
    assert extract_sql("I don't know") == ""
    assert extract_sql(format_answer("SELECT a FROM b;")) == "SELECT a FROM b"


def test_schema_shows_keys(db):
    text = schema_text(db)
    assert "id INTEGER PRIMARY KEY" in text and "REFERENCES customer(id)" in text


def test_schema_shows_example_values(db):
    assert "city TEXT ['Oslo', 'Rome']" in schema_text(db)
    assert "[" not in schema_text(db, values=False)


def test_sample_is_fixed_and_spread_out():
    rows = [{"id": i} for i in range(1000)]
    picked = sample(rows, 100)
    assert picked == sample(rows, 100) and len(picked) == 100 and picked[-1]["id"] > 900
    assert sample(rows, None) == rows


def test_partial_credit_never_beats_a_correct_answer(db):
    gold = "SELECT name FROM customer ORDER BY name"
    right = shaped(score(format_answer(gold), db, gold))
    near = shaped(score(format_answer("SELECT name FROM customer ORDER BY name DESC"), db, gold))
    typo = shaped(score(format_answer("SELECT nme FROM customer"), db, gold))
    runs = shaped(score(format_answer("SELECT amount FROM orders"), db, gold))
    assert right == 1.0 > 0.5 > near > typo > runs == 0.0


def test_shaped_reward_orders_real_mistakes(db):
    def r(sql, gold):
        return shaped(score(format_answer(sql), db, gold))

    gold = "SELECT city, count(*) FROM customer GROUP BY city"
    extra = r("SELECT count(*), city, max(name) FROM customer GROUP BY city", gold)
    assert 0.2 < extra < 0.4                                                    # an extra column, and swapped order
    assert 0.2 < r("SELECT city FROM customer GROUP BY city", gold) < 0.4       # a missing column
    assert r("SELECT 1", gold) == 0                                             # matches a count of 1 by luck
    # a real column taken from the wrong table: it crashes, but still beats a crash with the wrong tables
    gold = "SELECT T1.city FROM customer AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id WHERE T2.amount > 6"
    close = r("SELECT T2.city FROM customer AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id WHERE T2.amount > 6", gold)
    assert 0.3 > close > r("SELECT city FROM orders WHERE amount > 6", gold) > r("nonsense", gold) == 0


@pytest.mark.parametrize("sql", ["SELECT 1", "SELECT * FROM customer, orders", "SELECT count(*) FROM customer, orders",
                                 "SELECT * FROM customer", "SELECT name FROM customer WHERE 0"])
def test_lazy_queries_earn_little(db, sql):
    assert shaped(score(format_answer(sql), db, "SELECT name FROM customer WHERE city = 'Rome'")) < 0.25


def test_schema_used_follows_aliases(db):
    used = schema_used('SELECT T1.name AS n FROM customer AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id '
                       'WHERE T1.city = "Oslo" AND amount > 1 ORDER BY n', db)
    assert used == {("customer",), ("orders",), ("customer", "name"), ("customer", "id"), ("orders", "customer_id"),
                    ("customer", "city"), ("orders", "amount")}
    assert ("orders", "city") in schema_used("SELECT T1.city FROM orders AS T1", db)
    assert ("?", "height") in schema_used("SELECT height FROM orders", db)
    nested = schema_used("WITH x AS (SELECT city FROM customer) SELECT x.city, s.a FROM x, (SELECT amount AS a FROM orders) s", db)
    assert nested == {("customer",), ("orders",), ("customer", "city"), ("orders", "amount")}


def test_column_overlap():
    assert column_overlap([("a", 1), ("b", 2)], [(1, "a"), (2, "b")]) == 1.0
    assert column_overlap([(1,)], [(1, "a")]) == pytest.approx(2 / 3)
    assert column_overlap([(3,)], [(1,)]) == 0 == column_overlap([], [(1,)])


def test_only_hard(tmp_path):
    (tmp_path / "h.json").write_text('{"samples": 8, "right": {"a": 8, "b": 7, "c": 0}}')
    assert [r["id"] for r in only_hard([{"id": x} for x in "abc"], tmp_path / "h.json")] == ["b", "c"]


def test_reward_function_in_trl_format(db):
    gold = "SELECT count(*) FROM customer"
    completions = [[{"role": "assistant", "content": format_answer(s)}] for s in (gold, "SELECT count(*) FROM orders WHERE id=1")]
    logged = {}
    r = make_reward("binary")(prompts=None, completions=completions, db_path=[db] * 2, gold_sql=[gold] * 2,
                              log_metric=lambda k, v: logged.update({k: v}))
    assert r == [1.0, 0.0] and logged["sql/correct"] == 0.5


def test_cte_names_are_not_tables():
    assert tables_in("WITH x AS (SELECT * FROM orders) SELECT * FROM x JOIN customer c ON 1") == {"orders", "customer"}


def test_splits_share_no_databases_and_grpo_drops_empty_answers(spider):
    train, val, test = (load_split(spider, s) for s in ("train", "val", "test"))
    names = [{r["db_id"] for r in x} for x in (train, val, test)]
    assert all(names) and not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])
    assert len(for_sft(train)) == len(train)
    assert not any("Paris" in r["gold_sql"] for r in for_grpo(train))


def test_paired_comparison():
    c = paired([0] * 50 + [1] * 50, [1] * 20 + [0] * 30 + [1] * 50)
    assert round(c["gain"]) == 20 and c["low"] > 0 and c["p"] < 0.001
    assert paired([1, 0], [1, 0])["p"] == 1.0


def test_compare_counts_wins_and_losses(tmp_path, capsys):
    import json

    from scripts.compare import main, mcnemar

    def save(name, right):
        rec = [{"id": i, "db_id": f"d{i % 2}", "question": "q", "gold_sql": "g", "pred_sql": str(c), "correct": c,
                "kind": "correct" if c else "wrong tables", "error": None} for i, c in enumerate(right)]
        (tmp_path / f"val-{name}.json").write_text(json.dumps({"records": rec}))

    save("a", [True, False, False, False])
    save("b", [False, True, True, False])
    (tmp_path / "log.json").write_text(json.dumps([{"reward": 0.5}, {"reward": 0.7}, {"train_runtime": 1}]))
    main(["a", "b", "--results", str(tmp_path), "--log", str(tmp_path / "log.json")])
    out = capsys.readouterr().out
    assert "+25.0 points on 4 questions" in out and "newly right 2, newly wrong 1" in out
    assert mcnemar(5, 5) == 1.0 and abs(mcnemar(8, 0) - 2 / 256) < 1e-12


@pytest.mark.parametrize("pred, gold, expected", [
    ("SELECT city FROM orders", "SELECT city FROM customer", "crash: real column, wrong table"),
    ("SELECT T1.height FROM customer AS T1", "SELECT city FROM customer", "crash: column does not exist"),
    ("SELECT a FROM shops", "SELECT city FROM customer", "crash: table does not exist"),
    ("SELECT id, name, city FROM customer", "SELECT city, name FROM customer", "runs: extra column, otherwise right"),
    ("SELECT name FROM customer", "SELECT id, name FROM customer", "runs: missing column, otherwise right"),
    ("SELECT id, amount FROM orders", "SELECT city FROM customer", "runs: extra column and other errors"),
    ("SELECT name FROM customer ORDER BY name DESC", "SELECT name FROM customer ORDER BY name", "runs: right rows, wrong order"),
    ("SELECT name FROM customer WHERE city = 'Rome'", "SELECT name FROM customer WHERE city = 'Oslo'",
     "runs: right tables and columns, wrong logic"),
    ("SELECT name FROM customer WHERE id = 2", "SELECT name FROM customer WHERE city = 'Oslo'",
     "runs: read different tables or columns"),
    ("SELECT name FROM customer WHERE city = 'Paris'", "SELECT name FROM customer", "runs: returned nothing"),
])
def test_mistakes_are_sorted_into_kinds(db, pred, gold, expected):
    from scripts.mistakes import kind

    assert kind(pred, gold, db) == expected


def test_mistake_counts(spider, tmp_path, capsys):
    import json

    from scripts.mistakes import main

    rows = load_split(spider, "val")
    pred = ["", "SELECT city FROM orders", "SELECT count(*) FROM orders"]
    rows = [r | {"gold_sql": "SELECT count(*) FROM customer"} for r in rows]
    records = [{"id": r["id"], "db_id": r["db_id"], "question": "q", "gold_sql": r["gold_sql"], "correct": i > 1,
                "pred_sql": pred[min(i, 2)]} for i, r in enumerate(rows)]
    (tmp_path / "val-m.json").write_text(json.dumps({"records": records}))
    assert main(["--name", "m", "--data", str(spider.parent), "--results", str(tmp_path)]) == {
        "crash: other": 1, "crash: real column, wrong table": 1}
    assert f"Lucky: {len(rows) - 2} of {len(rows) - 2} right answers" in capsys.readouterr().out


def test_signal_counts_what_each_reward_can_teach():
    from scripts.find_hard import signal

    def g(*answers):
        return [{"correct": c, "schema": s, "columns": 0.0, "near": s} for c, s in answers]

    out = signal([g((1, 1), (1, 1)), g((1, 1), (0, 0.5)), g((0, 0.5), (0, 0.9)), g((0, 0.5), (0, 0.5))])
    assert (out["binary"]["learnable"], out["shaped"]["learnable"]) == (0.25, 0.5)
    assert out["binary"]["spread"] == 0 < out["near"]["spread"]


def test_nearness_counts_mistakes_not_style(db):
    from sqlrl.rewards import nearness

    gold = ('SELECT T1.name, count(*) FROM customer AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id '
            'WHERE T1.city = "Oslo" AND T2.amount > 6 GROUP BY T1.id ORDER BY count(*) DESC LIMIT 1')
    same = ("select c.name, COUNT(*) AS n from orders o join customer c on o.customer_id = c.id "
            "where o.amount > 6 and c.city = 'Oslo' group by c.id order by count(*) desc limit 1")
    assert nearness(same, gold, db) == 1.0
    one = nearness(same.replace("'Oslo'", "'Rome'"), gold, db)
    wrong_table = nearness(same.replace("c.city", "o.city"), gold, db)
    two = nearness(same.replace("'Oslo'", "'Rome'").replace("limit 1", ""), gold, db)
    assert 1 > one == wrong_table > 0.8 and 0.5 > two > 0.35
    assert nearness("SELECT 1", "SELECT count(*) FROM customer", db) == 0 == nearness("not sql (", gold, db)


def test_lucky_answers_are_found(db):
    from sqlrl.variants import holds_up, make_variants, variants

    make_variants([db])
    assert len(variants(db)) == 3
    gold = "SELECT count(*) FROM customer"
    assert holds_up("SELECT count(id) FROM customer", gold, db)
    assert not holds_up("SELECT count(*) FROM orders", gold, db)    # both tables happen to have 3 rows
    assert not holds_up("SELECT 3", gold, db)
    # the join changes nothing, so leaving it out is right
    assert holds_up("SELECT count(*) FROM orders", "SELECT count(*) FROM orders o JOIN customer c ON o.customer_id = c.id", db)


def _split_words(text):
    import re

    return re.findall(r"\s*\w+|\s*[^\w\s]|\s+", text)


def _blamed(sql, refs, db):
    from sqlrl.blame import FLOOR, weights

    text = format_answer(sql)
    tokens = _split_words(text)
    assert "".join(tokens) == text
    w = weights(tokens, text, refs, db)
    assert len(w) == len(tokens) and sum(w) <= len(w) + 1e-6 and min(w) > 0
    return None if len(set(w)) == 1 else " ".join("".join(t for t, x in zip(tokens, w) if x > FLOOR).split())


def test_blame_lands_on_the_wrong_part(db):
    gold = "SELECT name FROM customer WHERE city = 'Oslo' ORDER BY name LIMIT 1"
    assert _blamed(gold.replace("Oslo", "Rome"), [gold], db) == "city = 'Rome'"
    assert _blamed(gold.replace("name FROM", "id FROM"), [gold], db) == "id"
    assert _blamed(gold.replace("LIMIT 1", "LIMIT 2"), [gold], db) == "2"
    join = "SELECT T1.name FROM customer AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id WHERE T1.city = 'Oslo'"
    assert _blamed(join.replace("T1.city", "T2.city"), [join], db) == "T2.city = 'Oslo'"
    # the mistake is inside the subquery, so the condition around it is not blamed
    nested = "SELECT name FROM customer WHERE id IN (SELECT customer_id FROM orders WHERE amount > 6)"
    assert _blamed(nested.replace("6", "9"), [nested], db) == "amount > 9"


def test_blame_is_even_when_the_wrong_part_is_unknown(db):
    gold = "SELECT name FROM customer WHERE city = 'Oslo'"
    assert _blamed("SELECT name FROM customer", [gold], db) is None          # something is only missing
    assert _blamed("SELECT ((( FROM", [gold], db) is None                    # does not parse
    assert _blamed("SELECT 1", [gold], db) is None                           # nothing in common
    # a right answer from the same group, written another way, is a better guide than the reference
    other = "SELECT T1.name FROM customer AS T1 WHERE T1.id IN (1, 3)"
    assert _blamed("SELECT T1.name FROM customer AS T1 WHERE T1.id IN (1, 3) LIMIT 1", [gold, other], db) == "1"


def test_blame_cannot_be_gamed(db):
    """Whatever the text, no token gets a negative weight (which would reward it) and the total never grows."""
    import random

    from sqlrl.blame import CAP, weights

    rng = random.Random(0)
    gold = "SELECT T1.name, count(*) FROM customer AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id GROUP BY T1.id"
    words = _split_words(gold) + [" customer", " orders", " (", ")", " AND", " WHERE", " 'x'", '"', "é", "\n", "```", ";", "--", "/*"]
    for _ in range(400):
        tokens = [rng.choice(words) if rng.random() < 0.3 else t for t in _split_words(format_answer(gold))]
        w = weights(tokens, "".join(tokens), [gold], db)
        assert len(w) == len(tokens) and all(0 < x <= CAP for x in w) and sum(w) <= len(w) + 1e-6


def test_voting_uses_only_what_the_queries_return(db):
    from scripts.vote import pick

    def go(first, *others):
        return {k: v for k, v in pick(first, list(others), db).items()}

    good, same, other = "SELECT count(*) FROM customer WHERE city = 'Oslo'", "SELECT count(id) FROM customer WHERE city = 'Oslo'", "SELECT max(id) FROM customer"
    crash, empty = "SELECT nme FROM customer", "SELECT name FROM customer WHERE city = 'Paris'"
    assert go(crash, good, same, other) == {"vote": good, "fix": good}      # two ways of writing the same answer agree
    assert go(other, good, same) == {"vote": good, "fix": other}            # fix trusts a first choice that works
    assert go(empty, empty, good) == {"vote": good, "fix": good}            # an empty result loses to a real one
    assert go(empty, empty, crash) == {"vote": empty, "fix": empty}
    assert go(crash, crash) == {"vote": crash, "fix": crash}
    assert go(other, good) == {"vote": other, "fix": other}                 # a tie goes to the first choice
