"""Stage 2: supervised fine-tuning on Spider's question and SQL pairs."""
import argparse
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from sqlrl.data import download, fits, for_sft, load_split
from sqlrl.training import BASE_MODEL, OnSave, TimeBudget, last_checkpoint, lora, model_dtype, precision, save_merged


def main(argv=None, on_save=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/sft")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--minutes", type=float, default=90)
    a = p.parse_args(argv)

    spider, out = download(a.data), Path(a.out)
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    args = SFTConfig(
        output_dir=str(out), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accumulate,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=20, max_length=a.max_length,
        gradient_checkpointing=True, logging_steps=10, save_steps=100, save_total_limit=1,
        report_to="none", seed=0, model_init_kwargs={"dtype": model_dtype()}, **precision(),
    )
    trainer = SFTTrainer(
        model=a.model, args=args, processing_class=tokenizer, peft_config=lora(a.rank),
        train_dataset=Dataset.from_list(fits(for_sft(load_split(spider, "train")), tokenizer, a.max_length)),
        callbacks=[TimeBudget(a.minutes)] + ([OnSave(on_save)] if on_save else []),
    )
    trainer.train(resume_from_checkpoint=last_checkpoint(out))
    save_merged(trainer, tokenizer, out)


if __name__ == "__main__":
    main()
