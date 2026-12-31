"""Before GRPO: answer every training question several times and record how often the model is right.

A question it always gets right gives every sample the same reward, so GRPO learns nothing from it.
"""
import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

from scripts.mistakes import kind
from sqlrl.data import download, fits, for_grpo, load_split, sample
from sqlrl.rewards import REWARDS, score
from sqlrl.variants import make_variants


def generate_vllm(model, prompts, n, max_new_tokens):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    # temperature 1, the same as in GRPO training
    outs = llm.chat(prompts, SamplingParams(n=n, temperature=1.0, max_tokens=max_new_tokens))
    return [[o.text for o in out.outputs] for out in outs]


def signal(groups: list[list[dict]]) -> dict:
    """How much each reward can teach, measured on saved answers.

    learnable: questions where it does not give every answer the same reward
    spread:    average gap between a wrong answer and the average wrong answer to the same question
    """
    out = {}
    for name, reward in REWARDS.items():
        values = [[reward(s) for s in g] for g in groups]
        gaps = []
        for g, v in zip(groups, values):
            wrong = [x for s, x in zip(g, v) if not s["correct"]]
            gaps += [abs(x - sum(wrong) / len(wrong)) for x in wrong]
        out[name] = {"learnable": sum(max(v) - min(v) > 0.01 for v in values) / len(groups),
                     "spread": sum(gaps) / max(1, len(gaps))}
    return out


def main(argv=None, generate=generate_vllm):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="runs/sft/merged")
    p.add_argument("--data", default="data")
    p.add_argument("--split", choices=["train", "val"], default="train", help="val only to study the reward, never to train")
    p.add_argument("--out", default="runs/hard.json")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-prompt", type=int, default=2048)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    rows = for_grpo(load_split(download(a.data), a.split))
    rows = sample(fits(rows, AutoTokenizer.from_pretrained(a.model), a.max_prompt), a.limit)
    make_variants(r["db_path"] for r in rows)
    answers = generate(a.model, [r["prompt"] for r in rows], a.samples, a.max_new_tokens)
    with ThreadPoolExecutor(8) as pool:
        groups = list(pool.map(lambda x: [score(t, x[0]["db_path"], x[0]["gold_sql"]) for t in x[1]], zip(rows, answers)))
        wrong = Counter((s["sql"], r["gold_sql"], r["db_path"]) for r, g in zip(rows, groups) for s in g if not s["correct"])
        kinds = Counter()
        for k, n in zip(pool.map(lambda x: kind(*x), wrong), wrong.values()):
            kinds[k] += n
    right = [sum(int(s["correct"]) for s in g) for g in groups]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, "samples": a.samples,
                               "right": {r["id"]: k for r, k in zip(rows, right)}}))
    # every answer, so that new reward ideas can be tried on them without training
    out.with_name(out.stem + "-answers.json").write_text(json.dumps(
        [{"id": r["id"], "gold_sql": r["gold_sql"], "scores": g} for r, g in zip(rows, groups)]))
    print(f"How many of {a.samples} answers were right, over {len(rows)} {a.split} questions:")
    for k, n in sorted(Counter(right).items()):
        print(f"  {k}/{a.samples}: {n:5d}  ({100 * n / len(rows):.0f}%)")
    print(f"Hard questions: {sum(k < a.samples for k in right)}")
    print(f"Kinds of wrong answers ({sum(kinds.values())} in total):")
    for k, n in kinds.most_common():
        print(f"  {n:6d}  {100 * n / sum(kinds.values()):3.0f}%  {k}")
    print("What each reward could teach:\n  reward   learnable questions   spread among wrong answers")
    for k, v in signal(groups).items():
        print(f"  {k:8s} {100 * v['learnable']:12.1f}%   {v['spread']:18.3f}")
    lucky = {(s["sql"], r["gold_sql"]): r["question"] for r, g in zip(rows, groups) for s in g
             if s["correct"] and not s["robust"]}
    total = sum(int(s["correct"] and not s["robust"]) for g in groups for s in g)
    print(f"Right rows, but wrong on smaller copies of the database: {total} of {sum(right)} right answers")
    for (sql, gold), question in random.Random(0).sample(sorted(lucky.items()), min(8, len(lucky))):
        print(f"\n  {question}\n    gold: {gold}\n    pred: {sql}")


if __name__ == "__main__":
    main()
