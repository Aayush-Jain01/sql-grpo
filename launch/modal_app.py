"""Run any stage on a Modal GPU.

    modal run launch/modal_app.py::prepare
    modal run launch/modal_app.py::evaluate --name base
    modal run --detach launch/modal_app.py::sft
    modal run --detach launch/modal_app.py::grpo --reward binary --steps 20 --out grpo-pilot
    modal run launch/modal_app.py::curve --name grpo-binary-hard
"""
import modal

app = modal.App("sql-grpo")
volume = modal.Volume.from_name("sql-grpo", create_if_missing=True)
REQUIREMENTS = [
    line.strip()
    for name in ("requirements.txt", "requirements-gpu.txt")
    if modal.is_local()
    for line in open(name)
    if line.strip() and not line.startswith(("#", "-r"))
]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*REQUIREMENTS)
    .env({"HF_HOME": "/vol/hf", "PYTHONPATH": "/app", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("sqlrl", "/app/sqlrl")
    .add_local_dir("scripts", "/app/scripts")
)
common = dict(image=image, volumes={"/vol": volume}, cpu=4, memory=16384)
HOUR = 3600


def resolve(model: str) -> str:
    """'sft' means /vol/runs/sft/merged. Anything with a slash is a Hugging Face name."""
    return model if "/" in model else f"/vol/runs/{model}/merged"


@app.function(image=image, volumes={"/vol": volume}, timeout=HOUR // 2)
def prepare():
    from sqlrl.data import download, for_grpo, load_split

    spider = download("/vol/data")
    volume.commit()
    train, val, test = (load_split(spider, s) for s in ("train", "val", "test"))
    print(f"train {len(train)}, usable for GRPO {len(for_grpo(train))}, val {len(val)}, test {len(test)}")


@app.function(gpu="A10", timeout=HOUR, **common)
def evaluate(name: str, model: str = "", split: str = "val", limit: int = 0):
    from scripts.evaluate import main

    source = resolve(model or ("Qwen/Qwen2.5-Coder-1.5B-Instruct" if name == "base" else name))
    argv = ["--name", name, "--model", source, "--split", split, "--data", "/vol/data", "--out", "/vol/results", "--vllm"]
    summary = main(argv + (["--limit", str(limit)] if limit else []))
    volume.commit()
    return summary


@app.local_entrypoint()
def curve(name: str, steps: int = 600, every: int = 100):
    """Score every checkpoint of a GRPO run on validation, plus the final model."""
    try:
        saved = {entry.path.rstrip("/").split("/")[-1] for entry in volume.listdir(f"runs/{name}")}
    except (modal.exception.NotFoundError, FileNotFoundError):
        saved = set()
    jobs = [(f"{name}-{s}", f"/vol/runs/{name}/checkpoint-{s}") for s in range(every, steps, every)
            if f"checkpoint-{s}" in saved]
    if "merged" in saved:
        jobs.append((name, ""))
    else:
        print(f"{name} has not finished training. Checkpoints saved so far: {len(jobs)}")
    if not jobs:
        return
    results = list(evaluate.starmap(jobs, return_exceptions=True))
    print(f"\nValidation accuracy of {name}:")
    for (label, _), r in zip(jobs, results):
        print(f"  {label:28s}", f"{100 * r['accuracy']:.1f}%" if isinstance(r, dict) else f"failed: {r}")


@app.function(timeout=HOUR // 2, **common)
def mistakes(name: str, split: str = "val"):
    from scripts.mistakes import main

    main(["--name", name, "--split", split, "--data", "/vol/data", "--results", "/vol/results"])


@app.function(gpu="A10", timeout=HOUR, **common)
def vote(name: str, split: str = "val", samples: int = 8, temperatures: str = "1.0", limit: int = 0,
         save_first: bool = False):
    from scripts.vote import main

    source = "Qwen/Qwen2.5-Coder-1.5B-Instruct" if name == "base" else resolve(name)
    out = main(["--name", name, "--model", source, "--split", split, "--data", "/vol/data", "--out", "/vol/results",
                "--samples", str(samples), "--temperatures", *temperatures.split(",")]
               + (["--save-first"] if save_first else []) + (["--limit", str(limit)] if limit else []))
    volume.commit()
    return out


@app.local_entrypoint()
def final_test():
    """The one run on the test set, once every choice has been made on validation."""
    options = {"kwargs": {"split": "test"}, "return_exceptions": True}
    main_models = [("base",), ("sft",), ("grpo-binary-hard",)]
    voted = list(vote.starmap(main_models, kwargs={"split": "test", "save_first": True}, return_exceptions=True))
    # the reward comparison: the same 800 steps for each
    rewards = [("grpo-binary-hard-800", "/vol/runs/grpo-binary-hard/checkpoint-800"), ("grpo-near-hard", ""),
               ("grpo-parts-hard", "")]
    scored = list(evaluate.starmap(rewards, **options))
    print("\nTest accuracy:")
    for (name,), r in zip(main_models, voted):
        for label, acc in r.items() if isinstance(r, dict) else [(name, f"failed: {r}")]:
            print(f"  {label:28s}", acc if isinstance(acc, str) else f"{100 * acc:.1f}%")
    for (label, _), r in zip(rewards, scored):
        print(f"  {label:28s}", f"{100 * r['accuracy']:.1f}%" if isinstance(r, dict) else f"failed: {r}")


@app.function(gpu="A10", timeout=HOUR, **common)
def find_hard(model: str = "sft", limit: int = 0, split: str = "train", out: str = ""):
    from scripts.find_hard import main

    main(["--model", resolve(model), "--data", "/vol/data", "--split", split,
          "--out", f"/vol/runs/{out or ('hard' if split == 'train' else 'signal-' + split)}.json"]
         + (["--limit", str(limit)] if limit else []))
    volume.commit()


@app.function(gpu="A10", timeout=2 * HOUR, **common)
def sft(epochs: float = 2, minutes: float = 90, max_steps: int = -1, out: str = "sft"):
    from scripts.train_sft import main

    main(["--data", "/vol/data", "--out", f"/vol/runs/{out}", "--epochs", str(epochs),
          "--minutes", str(minutes), "--max-steps", str(max_steps)], on_save=volume.commit)
    volume.commit()


@app.function(gpu="A100-40GB", timeout=5 * HOUR, **common)
def grpo(reward: str, steps: int = 600, minutes: float = 180, lr: float = 1e-5, model: str = "sft", out: str = "",
         hard: bool = True):
    from scripts.train_grpo import main

    out = out or f"grpo-{reward}" + ("-hard" if hard else "")
    main(["--reward", reward, "--steps", str(steps), "--minutes", str(minutes), "--lr", str(lr),
          "--model", resolve(model), "--data", "/vol/data", "--out", f"/vol/runs/{out}", "--vllm"]
         + (["--hard", "/vol/runs/hard.json"] if hard else []),
         on_save=volume.commit)
    volume.commit()
