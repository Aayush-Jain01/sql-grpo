import json
import shutil
import sqlite3

import pytest

from demo.service import DATABASES, answer, db_file, describe

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture
def data(db, tmp_path):
    for name in DATABASES:
        folder = tmp_path / "spider_data" / "database" / name
        folder.mkdir(parents=True)
        shutil.copy(db, folder / f"{name}.sqlite")
    return tmp_path


def test_answer_keeps_a_first_query_that_works(db):
    calls = []

    def generate(messages, n, temperature):
        calls.append(n)
        return ["SELECT name, city FROM customer ORDER BY id"] * n

    r = answer("Who are the customers?", db, generate)
    assert calls == [1] and r["first"] is None and r["tried"] == 1
    assert r["columns"] == ["name", "city"] and r["rows"][0] == ["Ana", "Oslo"] and r["total"] == 3
    assert ["customer"] in r["read"] and ["customer", "city"] in r["read"]
    json.dumps(r)


def test_answer_tries_again_after_a_crash(db):
    r = answer("q", db, lambda m, n, t: ["SELECT nme FROM customer"] if n == 1 else ["SELECT count(*) FROM customer"] * n)
    assert r["rows"] == [[3]] and r["tried"] == 9 and "no such column" in r["first"]["error"]
    r = answer("q", db, lambda m, n, t: ["DROP TABLE customer"] * n)
    assert r["error"] and r["rows"] == [] and r["first"] is None
    assert sqlite3.connect(db).execute("SELECT count(*) FROM customer").fetchone() == (3,)


def test_describe_and_unknown_names(data):
    d = describe(data, "car_1")
    orders = next(t for t in d["tables"] if t["name"] == "orders")
    assert orders["rows"] == 3 and orders["columns"][1]["link"] == "customer" and orders["columns"][0]["key"]
    with pytest.raises(KeyError):
        db_file(data, "../../etc/passwd")


def test_web_saves_answers_and_limits_new_ones(data):
    from fastapi.testclient import TestClient

    from demo.web import build

    asked, memory = [], {}

    class Store:
        async def get(self, key):
            return memory.get(key)

        async def put(self, key, value):
            memory[key] = value

    async def model(question, name):
        asked.append(question)
        if question == "break":
            raise RuntimeError("no GPU")
        return {"sql": "SELECT 1"}

    web = TestClient(build(data, model, Store(), daily_limit=3))

    def ask(question, database="car_1"):
        return web.post("/api/ask", json={"question": question, "database": database})

    assert "Ask a database" in web.get("/").text
    assert len(web.get("/api/databases").json()) == 5 and web.get("/api/databases/nope").status_code == 404
    assert ask("How many?").json() == {"sql": "SELECT 1"}
    assert ask("  how   MANY? ").json()["saved"] and asked == ["How many?"]
    assert ask("", ).status_code == ask("x" * 301).status_code == 400 and ask("x", "nope").status_code == 404
    assert web.post("/api/ask", content="not json").status_code == 400
    assert ask("break").status_code == 503 and ask("third").status_code == 200
    assert ask("fourth").status_code == 429 and ask("how many?").status_code == 200
