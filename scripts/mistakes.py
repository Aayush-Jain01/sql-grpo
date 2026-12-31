"""Sort every wrong answer of a saved evaluation into specific kinds, with the partial credit each kind earns."""
import argparse
import itertools
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from sqlrl.data import download, load_split
from sqlrl.executor import is_ordered, run_gold, run_sql, same_result
from sqlrl.prompts import format_answer
from sqlrl.rewards import db_columns, near, score, shaped
from sqlrl.variants import holds_up, make_variants


def kind(pred_sql: str, gold_sql: str, db_path: str) -> str:
    gold, pred = run_gold(db_path, gold_sql), run_sql(db_path, pred_sql)
    if not pred.ok:
        missing = re.search(r"no such column: (.+)", pred.error)
        if missing:
            name = missing.group(1).split(".")[-1].strip(' "`[]').lower()
            real = any(name in columns for columns in db_columns(db_path).values())
            return "crash: real column, wrong table" if real else "crash: column does not exist"
        return "crash: table does not exist" if "no such table" in pred.error else "crash: other"
    if not pred.rows:
        return "runs: returned nothing"
    if not gold.rows:
        return "runs: should have returned nothing"
    ordered, have, want = is_ordered(gold_sql), len(pred.rows[0]), len(gold.rows[0])
    if have > want:
        fixed = any(same_result([tuple(r[i] for i in keep) for r in pred.rows], gold.rows, ordered)
                    for keep in itertools.islice(itertools.combinations(range(have), want), 500))
        return "runs: extra column, otherwise right" if fixed else "runs: extra column and other errors"
    if have < want:
        fixed = any(same_result(pred.rows, [tuple(r[i] for i in keep) for r in gold.rows], ordered)
                    for keep in itertools.islice(itertools.combinations(range(want), have), 500))
        return "runs: missing column, otherwise right" if fixed else "runs: missing column and other errors"
    if ordered and same_result(pred.rows, gold.rows, False):
        return "runs: right rows, wrong order"
    s = score(format_answer(pred_sql), db_path, gold_sql)
    return "runs: right tables and columns, wrong logic" if s["schema"] == 1 else "runs: read different tables or columns"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--examples", type=int, default=10, help="how many lucky answers to print")
    a = p.parse_args(argv)
    paths = {r["id"]: r["db_path"] for r in load_split(download(a.data), a.split)}
    records = json.loads((Path(a.results) / f"{a.split}-{a.name}.json").read_text())["records"]
    groups = defaultdict(list)
    for r in records:
        if not r["correct"]:
            db = paths[r["id"]]
            s = score(format_answer(r["pred_sql"]), db, r["gold_sql"]) if r["pred_sql"] else None
            credit = (shaped(s), near(s)) if s else (0.0, 0.0)
            groups[kind(r["pred_sql"], r["gold_sql"], db)].append(credit)
    wrong = sum(map(len, groups.values()))
    print(f"{a.name}: {wrong} wrong answers of {len(records)}\n count  share  shaped  near  (average partial credit)")
    for k, credits in sorted(groups.items(), key=lambda x: -len(x[1])):
        print(f"  {len(credits):4d}   {100 * len(credits) / wrong:3.0f}%   {sum(c[0] for c in credits) / len(credits):.2f}    "
              f"{sum(c[1] for c in credits) / len(credits):.2f}   {k}")
    right = [r for r in records if r["correct"]]
    make_variants(paths[r["id"]] for r in right)
    lucky = [r for r in right if not holds_up(r["pred_sql"], r["gold_sql"], paths[r["id"]])]
    print(f"\nLucky: {len(lucky)} of {len(right)} right answers fail on smaller copies of the database")
    print(f"Accuracy {100 * len(right) / len(records):.1f}%, or {100 * (len(right) - len(lucky)) / len(records):.1f}% without them")
    for r in random.Random(0).sample(lucky, min(a.examples, len(lucky))):
        print(f"\n  {r['db_id']}: {r['question']}\n    gold: {r['gold_sql']}\n    pred: {r['pred_sql']}")
    return {k: len(v) for k, v in groups.items()}


if __name__ == "__main__":
    main()
