"""Answer each question several times, run every query, and keep the result most of them agree on.

Never looks at the reference answer when choosing, so it works the same way in real use.

vote: drop queries that crash, prefer results that are not empty, then take the most common result
fix:  keep the model's first choice, and only vote if that one crashes or returns nothing
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

from sqlrl.data import download, load_split, sample
from sqlrl.executor import is_ordered, run_sql, same_result
from sqlrl.prompts import build_messages, extract_sql
from sqlrl.rewards import score
from sqlrl.training import BASE_MODEL

from scripts.evaluate import full_model, save


def generate_vllm(model, prompts, n, temperatures, max_new_tokens):
    """The model's first choice for every prompt, and n random samples at each temperature."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    first = [o.outputs[0].text for o in llm.chat(prompts, SamplingParams(temperature=0, max_tokens=max_new_tokens))]
    samples = {t: [[x.text for x in o.outputs]
                   for o in llm.chat(prompts, SamplingParams(n=n, temperature=t, max_tokens=max_new_tokens))]
               for t in temperatures}
    return first, samples


def pick(first: str, others: list[str], db_path: str) -> dict[str, str]:
    """The answer each strategy gives. `first` is the model's own top choice and counts as one vote."""
    answers = [first, *others]
    sql = [extract_sql(a) for a in answers]
    results = {q: run_sql(db_path, q) for q in dict.fromkeys(sql)}
    usable = [i for i, q in enumerate(sql) if results[q].ok]
    usable = [i for i in usable if results[sql[i]].rows] or usable
    groups = []  # answers that return the same rows, in the order they first appear
    for i in usable:
        for g in groups:
            a, b = sql[i], sql[g[0]]
            if a == b or (is_ordered(a) == is_ordered(b) and same_result(results[a].rows, results[b].rows, is_ordered(a))):
                g.append(i)
                break
        else:
            groups.append([i])
    # max keeps the earliest of equals, so a tie goes to the model's first choice when it is usable
    voted = answers[max(groups, key=len)[0]] if groups else first
    return {"vote": voted, "fix": first if 0 in usable and results[sql[0]].rows else voted}


def main(argv=None, generate=generate_vllm):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--name", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--temperatures", type=float, nargs="+", default=[1.0])
    p.add_argument("--save-first", action="store_true", help="also save the first choices, as an ordinary evaluation")
    p.add_argument("--max-new-tokens", type=int, default=256)
    a = p.parse_args(argv)

    rows = sample(load_split(download(a.data), a.split), a.limit)
    prompts = [build_messages(r["question"], r["db_path"]) for r in rows]
    first, samples = generate(full_model(a.model), prompts, a.samples, a.temperatures, a.max_new_tokens)

    def right(r, text):
        return bool(score(text, r["db_path"], r["gold_sql"])["correct"])

    lines, out = [], {}
    if a.save_first:
        out[a.name] = save(rows, first, a.name, a.model, a.split, a.out, show=False)["accuracy"]
    with ThreadPoolExecutor(8) as pool:
        top = list(pool.map(right, rows, first))
        lines.append(("first choice", sum(top) / len(rows), 0, 0))
        for t in a.temperatures:
            picks = list(pool.map(lambda x: pick(x[1], x[2], x[0]["db_path"]), zip(rows, first, samples[t])))
            for how in ("vote", "fix"):
                texts = [x[how] for x in picks]
                name = f"{a.name}-{how}" + ("" if t == 1.0 else f"-t{t}")
                out[name] = save(rows, texts, name, a.model, a.split, a.out, show=False)["accuracy"]
                now = list(pool.map(right, rows, texts))
                lines.append((name.removeprefix(a.name + "-"), out[name], sum(n and not b for n, b in zip(now, top)),
                              sum(b and not n for n, b in zip(now, top))))
            some = list(pool.map(lambda x: x[0] or any(right(x[1], s) for s in x[2]), zip(top, rows, samples[t])))
            lines.append((f"any answer right (t{t})", sum(some) / len(rows), None, None))
    print(f"\n{a.name}, {len(rows)} {a.split} questions, {a.samples} samples each")
    for label, acc, won, lost in lines:
        print(f"  {label:26s} {100 * acc:.1f}%" + (f"   newly right {won}, newly wrong {lost}" if won is not None else "   (best that any choice could do)"))
    return out


if __name__ == "__main__":
    main()
