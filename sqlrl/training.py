"""Pieces shared by the SFT and GRPO scripts."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def precision() -> dict:
    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False, "use_cpu": True}
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)  # False on a T4
    return {"bf16": bf16, "fp16": not bf16}


def model_dtype():
    p = precision()
    return torch.bfloat16 if p["bf16"] else torch.float16 if p["fp16"] else torch.float32


def lora(rank: int) -> LoraConfig:
    return LoraConfig(r=rank, lora_alpha=2 * rank, target_modules="all-linear", task_type="CAUSAL_LM")


def last_checkpoint(out: str | Path) -> str | None:
    return get_last_checkpoint(str(out)) if Path(out).is_dir() else None


def save_merged(trainer, tokenizer, out: Path) -> None:
    """Fold the LoRA update into the weights, so the next stage loads an ordinary model."""
    merged = trainer.accelerator.unwrap_model(trainer.model).merge_and_unload()
    if torch.cuda.is_available():
        merged = merged.to(model_dtype())
    merged.save_pretrained(out / "merged")
    tokenizer.save_pretrained(out / "merged")
    (out / "log.json").write_text(json.dumps(trainer.state.log_history, indent=1))


class TimeBudget(TrainerCallback):
    """Stop cleanly, with a checkpoint, once the time limit is reached. Protects the GPU bill."""

    def __init__(self, minutes: float):
        self.deadline = time.monotonic() + 60 * minutes

    def on_step_end(self, args, state, control, **_):
        if time.monotonic() > self.deadline:
            print(f"Time budget reached at step {state.global_step}: saving and stopping.")
            control.should_save = control.should_training_stop = True
        return control


class OnSave(TrainerCallback):
    def __init__(self, fn):
        self.fn = fn

    def on_save(self, *_, **__):
        self.fn()
