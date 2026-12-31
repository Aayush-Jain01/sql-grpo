"""Execution accuracy for one model. Use --split val while tuning, and --split test once at the end."""
import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from sqlrl.data import download, load_split, sample
from sqlrl.executor import run_gold
from sqlrl.prompts import build_messages
from sqlrl.rewards import score
from sqlrl.training import BASE_MODEL, model_dtype


def generate_vllm(model, prompts, max_new_tokens):
    from vllm import LLM, SamplingParams

    # fixed dtype: a model saved on a T4 is FP16, and every model should be scored in the same format
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    outs = llm.chat(prompts, SamplingParams(temperature=0, max_tokens=max_new_tokens))
    return [o.outputs[0].text for o in outs]


def generate_hf(model, prompts, max_new_tokens, batch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=model_dtype()).to(device).eval()
    texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
    answers = [""] * len(texts)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            # Qwen's default repetition_penalty of 1.1 also applies to the prompt, so it discourages
            # copying column names from the schema. Plain greedy decoding, the same as the vLLM path.
            out = lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0,
                              pad_token_id=tok.pad_token_id)
        for i, text in zip(idx, tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)):
            answers[i] = text
        print(f"{min(s + batch, len(order))}/{len(order)}", flush=True)
    return answers


def full_model(path: str) -> str:
    """A training checkpoint holds only the LoRA update, so fold it into its base model first.

    Runs in its own process: vLLM needs one where torch has not touched the GPU.
    """
    if not (Path(path) / "adapter_config.json").exists():
        return path
    out = tempfile.mkdtemp()
    subprocess.run([sys.executable, "-m", "scripts.merge", path, out], check=True)
    return out


def error_kind(s: dict) -> str:
    if s["correct"]:
        return "correct"
    e = (s["error"] or "").lower()
    if not s["sql"]:
        return "no query"
    if "no such column" in e or "no such table" in e:
        return "invented column or table"
    if e:
        return "other SQL error"
    return "wrong tables" if s["tables"] < 1 else "right tables, wrong rows"


def save(rows, texts, name, model, split, out, show=True) -> dict:
    """Score one answer per question and write the results file."""
    records = []
    for r, text in zip(rows, texts):
        s = score(text, r["db_path"], r["gold_sql"])
        gold = run_gold(r["db_path"], r["gold_sql"])
        records.append({"id": r["id"], "db_id": r["db_id"], "question": r["question"], "gold_sql": r["gold_sql"],
                        "pred_sql": s["sql"], "correct": bool(s["correct"]), "runs": bool(s["runs"]),
                        "kind": error_kind(s), "gold_empty": bool(gold.ok and not gold.rows), "error": s["error"]})
    n, strict = len(records), [r for r in records if not r["gold_empty"]]
    summary = {"name": name, "model": model, "split": split, "n": n,
               "accuracy": sum(r["correct"] for r in records) / n,
               "accuracy_nonempty": sum(r["correct"] for r in strict) / max(1, len(strict)),
               "runs": sum(r["runs"] for r in records) / n,
               "kinds": dict(Counter(r["kind"] for r in records).most_common())}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{split}-{name}.json").write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    if show:
        print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--name", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--no-values", action="store_true", help="hide example values, to measure what they add")
    p.add_argument("--vllm", action="store_true")
    a = p.parse_args(argv)

    rows = sample(load_split(download(a.data), a.split), a.limit)
    prompts = [build_messages(r["question"], r["db_path"], not a.no_values) for r in rows]
    model = full_model(a.model)
    texts = (generate_vllm(model, prompts, a.max_new_tokens) if a.vllm
             else generate_hf(model, prompts, a.max_new_tokens, a.batch))
    return save(rows, texts, a.name, a.model, a.split, a.out)


if __name__ == "__main__":
    main()
