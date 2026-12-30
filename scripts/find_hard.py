"""Before GRPO: answer every training question several times and record how often the model is right.

A question it always gets right gives every sample the same reward, so GRPO learns nothing from it.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

from sqlrl.data import download, fits, for_grpo, load_split, sample
from sqlrl.rewards import score


def generate_vllm(model, prompts, n, max_new_tokens):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    # temperature 1, the same as in GRPO training
    outs = llm.chat(prompts, SamplingParams(n=n, temperature=1.0, max_tokens=max_new_tokens))
    return [[o.text for o in out.outputs] for out in outs]


def main(argv=None, generate=generate_vllm):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="runs/sft/merged")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/hard.json")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-prompt", type=int, default=2048)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    rows = for_grpo(load_split(download(a.data), "train"))
    rows = sample(fits(rows, AutoTokenizer.from_pretrained(a.model), a.max_prompt), a.limit)
    answers = generate(a.model, [r["prompt"] for r in rows], a.samples, a.max_new_tokens)
    with ThreadPoolExecutor(8) as pool:
        right = list(pool.map(lambda x: sum(int(score(t, x[0]["db_path"], x[0]["gold_sql"])["correct"]) for t in x[1]),
                              zip(rows, answers)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, "samples": a.samples,
                               "right": {r["id"]: k for r, k in zip(rows, right)}}))
    print(f"How many of {a.samples} answers were right, over {len(rows)} training questions:")
    for k, n in sorted(Counter(right).items()):
        print(f"  {k}/{a.samples}: {n:5d}  ({100 * n / len(rows):.0f}%)")
    print(f"Hard questions to train on: {sum(k < a.samples for k in right)}")


if __name__ == "__main__":
    main()
