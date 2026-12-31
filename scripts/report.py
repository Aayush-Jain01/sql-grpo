"""Compare saved evaluations on the same questions and write the results table into README.md."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ORDER = ["base", "sft", "grpo-binary", "grpo-binary-hard", "grpo-binary-hard-800", "grpo-shaped-hard",
         "grpo-near-hard", "grpo-parts-hard", "base-vote", "sft-vote", "grpo-binary-hard-vote"]


def paired(a, b, seed=0):
    """Gain of b over a in points, a 95% paired bootstrap interval, and an exact McNemar p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    idx = np.random.default_rng(seed).integers(0, len(d), (10_000, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    won, lost = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(won, won + lost).pvalue if won + lost else 1.0
    return {"gain": 100 * d.mean(), "low": 100 * lo, "high": 100 * hi, "won": won, "lost": lost, "p": p}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--results", default="results")
    p.add_argument("--readme", default="README.md")
    a = p.parse_args(argv)
    runs = {f.stem.removeprefix(f"{a.split}-"): json.loads(f.read_text())
            for f in Path(a.results).glob(f"{a.split}-*.json")}
    names = [n for n in ORDER if n in runs] + sorted(set(runs) - set(ORDER))
    if not names:
        raise SystemExit(f"No {a.split} results in {a.results}/")
    right = {n: {r["id"]: r["correct"] for r in runs[n]["records"]} for n in names}
    ids = sorted(set.intersection(*(set(v) for v in right.values())))
    ref = "sft" if "sft" in names else names[0]
    lines = [f"Spider {a.split} split, {len(ids)} questions. Gains are against `{ref}` on the same questions.", "",
             "| Model | Execution accuracy | Query runs | Gain (95% interval) | p |", "|---|---|---|---|---|"]
    for n in names:
        acc = 100 * np.mean([right[n][i] for i in ids])
        cells = ["", ""]
        if n != ref:
            c = paired([right[ref][i] for i in ids], [right[n][i] for i in ids])
            cells = [f"{c['gain']:+.1f} ({c['low']:+.1f} to {c['high']:+.1f})", f"{c['p']:.3f}"]
        lines.append(f"| {n} | {acc:.1f}% | {100 * runs[n]['summary']['runs']:.1f}% | {cells[0]} | {cells[1]} |")
    table = "\n".join(lines)
    print(table)
    readme = Path(a.readme)
    if readme.exists():
        text = readme.read_text()
        new = f"<!-- results:start -->\n{table}\n<!-- results:end -->"
        readme.write_text(re.sub(r"<!-- results:start -->.*?<!-- results:end -->", lambda _: new, text, flags=re.DOTALL))


if __name__ == "__main__":
    main()
