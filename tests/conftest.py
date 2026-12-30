import json
import sqlite3

import pytest


@pytest.fixture(scope="session")
def spider(tmp_path_factory):
    """A tiny stand-in with Spider's file layout: 5 shop databases and one test database."""
    root = tmp_path_factory.mktemp("data") / "spider_data"
    train, dev = [], []
    for k in range(6):
        db = f"shop_{k}"
        folder = root / "database" / db
        folder.mkdir(parents=True)
        c = sqlite3.connect(folder / f"{db}.sqlite")
        c.executescript("""
            CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id), amount REAL);
        """)
        c.executemany("INSERT INTO customer VALUES (?,?,?)", [(1, "Ana", "Oslo"), (2, "Ben", "Rome"), (3, "Cy", "Oslo")])
        c.executemany("INSERT INTO orders VALUES (?,?,?)", [(1, 1, 10.0 + k), (2, 1, 5.5), (3, 2, 7.25)])
        c.commit()
        c.close()
        (dev if k == 5 else train).extend([
            {"db_id": db, "question": "How many customers are there?", "query": "SELECT count(*) FROM customer"},
            {"db_id": db, "question": "List customer names by name.", "query": "SELECT name FROM customer ORDER BY name"},
            {"db_id": db, "question": "Who lives in Paris?", "query": "SELECT name FROM customer WHERE city = 'Paris'"},
        ])
    (root / "train_spider.json").write_text(json.dumps(train))
    (root / "dev.json").write_text(json.dumps(dev))
    return root


@pytest.fixture(scope="session")
def db(spider):
    return str(spider / "database" / "shop_0" / "shop_0.sqlite")
