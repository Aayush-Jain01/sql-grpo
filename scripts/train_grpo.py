"""Stages 3 and 4: GRPO from the SFT model, with a binary or a shaped reward."""
import argparse
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from sqlrl.data import download, fits, for_grpo, load_split, only_hard
from sqlrl.parts_trainer import PartsGRPOTrainer
from sqlrl.rewards import make_reward
from sqlrl.training import OnSave, TimeBudget, last_checkpoint, lora, model_dtype, precision, save_merged


def main(argv=None, on_save=None):
    p = argparse.ArgumentParser()
    p.add_argument("--reward", choices=["binary", "shaped", "near", "parts"], required=True)
    p.add_argument("--model", default="runs/sft/merged")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default=None)
    p.add_argument("--hard", help="file from find_hard.py: train only on questions the model can still get wrong")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--samples", type=int, default=8, help="answers per question")
    p.add_argument("--questions", type=int, default=4, help="questions per forward pass")
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-prompt", type=int, default=2048)
    p.add_argument("--save-steps", type=int, default=100, help="every checkpoint is kept, to score later")
    p.add_argument("--scale", choices=["none", "group"], default="none",
                   help="group divides by the spread within each question, which blows tiny partial credit up to full size")
    p.add_argument("--minutes", type=float, default=180)
    p.add_argument("--vllm", action="store_true", help="much faster sampling; needs requirements-gpu.txt")
    a = p.parse_args(argv)

    spider, out = download(a.data), Path(a.out or f"runs/grpo-{a.reward}")
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    vllm = dict(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3,
                vllm_max_model_length=4096) if a.vllm else {}
    rows = fits(for_grpo(load_split(spider, "train")), tokenizer, a.max_prompt)
    if a.hard:
        rows = only_hard(rows, a.hard)
    args = GRPOConfig(
        output_dir=str(out), max_steps=a.steps,
        per_device_train_batch_size=a.questions * a.samples, gradient_accumulation_steps=a.accumulate,
        num_generations=a.samples, max_completion_length=a.max_new_tokens, temperature=a.temperature,
        loss_type="grpo", scale_rewards=a.scale, beta=0.0,  # plain GRPO; the small learning rate and clipping limit drift
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=min(10, a.steps // 5),
        max_grad_norm=0.5, gradient_checkpointing=True, logging_steps=1,
        save_steps=a.save_steps, log_completions=False, report_to="none", seed=0,
        model_init_kwargs={"dtype": model_dtype()}, **precision(), **vllm,
    )
    # parts: the reward is binary, but the push against a wrong answer is aimed at its wrong parts
    trainer = (PartsGRPOTrainer if a.reward == "parts" else GRPOTrainer)(
        model=a.model, args=args, processing_class=tokenizer, peft_config=lora(a.rank),
        reward_funcs=make_reward("binary" if a.reward == "parts" else a.reward),
        train_dataset=Dataset.from_list(rows),
        callbacks=[TimeBudget(a.minutes)] + ([OnSave(on_save)] if on_save else []),
    )
    trainer.train(resume_from_checkpoint=last_checkpoint(out))
    save_merged(trainer, tokenizer, out)


if __name__ == "__main__":
    main()
