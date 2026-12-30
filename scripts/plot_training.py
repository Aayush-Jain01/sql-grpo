"""Plot reward against true accuracy during GRPO. If reward climbs alone, the reward is being gamed."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def smooth(y, k=10):
    k = min(k, len(y))
    return np.convolve(y, np.ones(k) / k, mode="valid")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+", help="for example runs/grpo-binary/log.json")
    p.add_argument("--out", default="results/training.png")
    a = p.parse_args(argv)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for path in a.logs:
        log = [r for r in json.loads(Path(path).read_text()) if "sql/correct" in r and "reward" in r]
        for ax, key in zip(axes, ("reward", "sql/correct")):
            y = smooth([r[key] for r in log])
            ax.plot(range(len(log) - len(y), len(log)), y, label=Path(path).parent.name)
    for ax, title in zip(axes, ("Reward", "Share of sampled queries that are correct")):
        ax.set(title=title, xlabel="GRPO step")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160)


if __name__ == "__main__":
    main()
