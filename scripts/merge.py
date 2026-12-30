"""Fold a LoRA checkpoint into its base model. Usage: python -m scripts.merge CHECKPOINT OUT"""
import sys

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(checkpoint, out):
    base = PeftConfig.from_pretrained(checkpoint).base_model_name_or_path
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    PeftModel.from_pretrained(model, checkpoint, torch_device="cpu").merge_and_unload().save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
