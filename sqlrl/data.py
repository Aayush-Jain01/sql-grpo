from __future__ import annotations

import hashlib
import json
import random
import zipfile
from pathlib import Path

from .executor import run_gold
from .prompts import build_messages, format_answer

REPO, FILE = "HAL-9001/spider-databases", "spider_data.zip"
SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
N_VAL_DBS = 15


def download(root: str | Path) -> Path:
    """Download Spider with its SQLite databases and check the published checksum."""
    root = Path(root)
    target = root / "spider_data"
    if (target / "dev.json").exists():
        return target
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILE, repo_type="dataset")
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("Spider archive does not match the expected checksum")
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        z.extractall(root)
    return target


def load_split(spider: str | Path, split: str) -> list[dict]:
    """train and val share no databases. test is Spider's official dev set."""
    spider = Path(spider)
    raw = json.loads((spider / ("dev.json" if split == "test" else "train_spider.json")).read_text())
    if split != "test":
        dbs = sorted({r["db_id"] for r in raw})
        random.Random(0).shuffle(dbs)
        val = set(dbs[: min(N_VAL_DBS, max(1, len(dbs) // 5))])
        raw = [r for r in raw if (r["db_id"] in val) == (split == "val")]
    rows = []
    for i, r in enumerate(raw):
        db = spider / "database" / r["db_id"] / f"{r['db_id']}.sqlite"
        rows.append({"id": f"{split}-{i}", "db_id": r["db_id"], "db_path": str(db.resolve()),
                     "question": r["question"], "gold_sql": r["query"]})
    return rows


def sample(rows: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    """A fixed random subset. The files are grouped by database, so the first n would cover only a few."""
    if not n or n >= len(rows):
        return rows
    keep = set(random.Random(seed).sample(range(len(rows)), n))
    return [r for i, r in enumerate(rows) if i in keep]


def fits(rows: list[dict], tokenizer, max_tokens: int) -> list[dict]:
    """Drop examples too long for training: cutting them short would cut off the answer."""
    def length(r):
        text = tokenizer.apply_chat_template(r["prompt"] + r.get("completion", []), tokenize=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    keep = [r for r in rows if length(r) <= max_tokens]
    print(f"Kept {len(keep)} of {len(rows)} examples that fit in {max_tokens} tokens")
    return keep


def for_sft(rows: list[dict]) -> list[dict]:
    rows = [r for r in rows if run_gold(r["db_path"], r["gold_sql"]).ok]
    return [{"prompt": build_messages(r["question"], r["db_path"]),
             "completion": [{"role": "assistant", "content": format_answer(r["gold_sql"])}]} for r in rows]


def only_hard(rows: list[dict], path: str | Path) -> list[dict]:
    """Keep questions the starting model does not always get right. The rest give every sample the same reward."""
    found = json.loads(Path(path).read_text())
    keep = [r for r in rows if found["right"].get(r["id"], 0) < found["samples"]]
    print(f"Kept {len(keep)} hard questions of {len(rows)}")
    return keep


def for_grpo(rows: list[dict]) -> list[dict]:
    """Drop questions whose right answer is an empty table: any query returning nothing would score 1."""
    keep = []
    for r in rows:
        gold = run_gold(r["db_path"], r["gold_sql"])
        if gold.ok and gold.rows:
            keep.append({"id": r["id"], "prompt": build_messages(r["question"], r["db_path"]),
                         "db_path": r["db_path"], "gold_sql": r["gold_sql"]})
    return keep
