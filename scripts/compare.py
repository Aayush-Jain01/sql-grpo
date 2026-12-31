"""Compare two saved evaluations question by question. Needs only the Python standard library.

    python scripts/compare.py sft grpo-binary --log runs/grpo-binary/log.json
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path


def mcnemar(won: int, lost: int) -> float:
    """Exact two-sided p-value: could this many wins and losses come from a fair coin?"""
    n = won + lost
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(won, lost) + 1)) / 2**n) if n else 1.0


def interval(diffs_by_db: dict, by_db: bool, rounds=5000, seed=0):
    """95% bootstrap interval for the gain in points, resampling questions or whole databases."""
    rng = random.Random(seed)
    groups = list(diffs_by_db.values()) if by_db else [[d] for ds in diffs_by_db.values() for d in ds]
    totals = [(sum(g), len(g)) for g in groups]
    gains = []
    for _ in range(rounds):
        pick = rng.choices(totals, k=len(totals))
        gains.append(100 * sum(t for t, _ in pick) / sum(n for _, n in pick))
    gains.sort()
    return gains[int(0.025 * rounds)], gains[int(0.975 * rounds)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--split", default="val")
    p.add_argument("--results", default="results")
    p.add_argument("--log", help="log.json of the training run, to show how the reward moved")
    p.add_argument("--examples", type=int, default=15, help="how many remaining mistakes to print")
    a = p.parse_args(argv)
    old, new = ({r["id"]: r for r in json.loads((Path(a.results) / f"{a.split}-{n}.json").read_text())["records"]}
                for n in (a.before, a.after))
    ids = sorted(set(old) & set(new))
    diffs = defaultdict(list)
    for i in ids:
        diffs[new[i]["db_id"]].append(int(new[i]["correct"]) - int(old[i]["correct"]))
    flat = [d for ds in diffs.values() for d in ds]
    won, lost = flat.count(1), flat.count(-1)
    print(f"{a.before} -> {a.after}: {100 * sum(flat) / len(flat):+.1f} points on {len(ids)} questions")
    print(f"  newly right {won}, newly wrong {lost}, p = {mcnemar(won, lost):.3f}")
    for label, by_db in (("questions", False), ("databases", True)):
        lo, hi = interval(diffs, by_db)
        print(f"  95% interval, resampling {label}: {lo:+.1f} to {hi:+.1f}")
    same = sum(old[i]["pred_sql"] == new[i]["pred_sql"] for i in ids)
    print(f"  identical SQL on {100 * same / len(ids):.0f}% of questions")

    print("\nGain per database (questions):")
    for db, ds in sorted(diffs.items(), key=lambda x: sum(x[1])):
        print(f"  {sum(ds):+4d}  {db} ({len(ds)})")

    print(f"\nWhat happened to each kind of answer ({a.before} -> {a.after}):")
    for (x, y), n in Counter((old[i]["kind"], new[i]["kind"]) for i in ids).most_common():
        if x != y:
            print(f"  {n:4d}  {x} -> {y}")

    if a.log:
        log = [r for r in json.loads(Path(a.log).read_text()) if "reward" in r]
        k = max(1, len(log) // 6)
        print("\nTraining, averaged over blocks of steps:")
        for key in ("reward", "sql/correct", "sql/runs", "sql/schema", "sql/columns", "sql/near", "parts/aimed", "frac_reward_zero_std", "entropy"):
            blocks = [[r[key] for r in log[s:s + k] if key in r] for s in range(0, len(log), k)]
            print(f"  {key:22s}", " ".join(f"{sum(b) / len(b):.3f}" for b in blocks if b))

    wrong = [new[i] for i in ids if not new[i]["correct"]]
    print(f"\n{min(a.examples, len(wrong))} of {len(wrong)} remaining mistakes:")
    for r in random.Random(0).sample(wrong, min(a.examples, len(wrong))):
        print(f"\n[{r['kind']}] {r['db_id']}: {r['question']}\n  gold: {r['gold_sql']}\n  pred: {r['pred_sql']}"
              + (f"\n  error: {r['error']}" if r["error"] else ""))


if __name__ == "__main__":
    main()
