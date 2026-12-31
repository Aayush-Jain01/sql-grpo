"""Every stage end to end on CPU with a tiny random model. Checks the plumbing, not the learning."""
import json

import pytest

pytest.importorskip("trl")
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    raw.train_from_iterator(["SELECT count FROM customer"], trainers.BpeTrainer(
        vocab_size=300, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = TEMPLATE
    path = tmp_path_factory.mktemp("model")
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=4096,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def test_full_pipeline(spider, tiny_model, tmp_path):
    from scripts import evaluate, find_hard, plot_training, report, train_grpo, train_sft

    data, runs, results = str(spider.parent), tmp_path / "runs", tmp_path / "results"
    train_sft.main(["--model", tiny_model, "--data", data, "--out", str(runs / "sft"), "--max-steps", "2", "--batch", "2"])
    find_hard.main(["--model", str(runs / "sft/merged"), "--data", data, "--out", str(runs / "hard.json"), "--samples", "2"],
                   generate=lambda model, prompts, n, _: [["no idea"] * n for _ in prompts])
    for reward in ("binary", "shaped", "near", "parts"):
        train_grpo.main(["--reward", reward, "--model", str(runs / "sft/merged"), "--data", data, "--out",
                         str(runs / f"grpo-{reward}"), "--hard", str(runs / "hard.json"), "--steps", "2", "--samples", "2", "--questions", "2",
                         "--accumulate", "1", "--max-new-tokens", "8", "--save-steps", "1"])
    # starting the same command with more steps resumes instead of starting again
    saves = []
    train_grpo.main(["--reward", "binary", "--model", str(runs / "sft/merged"), "--data", data, "--out",
                     str(runs / "grpo-binary"), "--steps", "3", "--samples", "2", "--questions", "2",
                     "--accumulate", "1", "--max-new-tokens", "8", "--save-steps", "1"], on_save=lambda: saves.append(1))
    assert len(saves) == 1
    log = json.loads((runs / "grpo-binary/log.json").read_text())
    assert any("sql/correct" in r for r in log)

    for name, model in [("base", tiny_model), ("sft", runs / "sft/merged"), ("grpo-binary", runs / "grpo-binary/merged"),
                        ("grpo-shaped", runs / "grpo-shaped/merged"),
                        ("grpo-shaped-1", runs / "grpo-shaped/checkpoint-1")]:
        s = evaluate.main(["--name", name, "--model", str(model), "--split", "test", "--data", data,
                           "--out", str(results), "--max-new-tokens", "8", "--batch", "2"])
        assert s["n"] == 3
    readme = tmp_path / "README.md"
    readme.write_text("a\n<!-- results:start -->\nold\n<!-- results:end -->\nb")
    report.main(["--results", str(results), "--readme", str(readme)])
    assert "grpo-shaped" in readme.read_text() and "old" not in readme.read_text()
    plot_training.main([str(runs / f"grpo-{r}/log.json") for r in ("binary", "shaped")] + ["--out", str(tmp_path / "t.png")])
    assert (tmp_path / "t.png").stat().st_size > 5000


def test_time_budget_stops_training(spider, tiny_model, tmp_path):
    from scripts import train_sft

    train_sft.main(["--model", tiny_model, "--data", str(spider.parent), "--out", str(tmp_path / "s"),
                    "--max-steps", "500", "--batch", "2", "--minutes", "0"])
    assert (tmp_path / "s/checkpoint-1").exists() and (tmp_path / "s/merged").exists()


def test_evaluation_ignores_the_models_own_sampling_defaults(tiny_model, tmp_path):
    """Qwen ships repetition_penalty=1.1, which discourages copying names from the schema."""
    import json as j
    import shutil

    from scripts.evaluate import generate_hf

    altered = tmp_path / "m"
    shutil.copytree(tiny_model, altered)
    config = altered / "generation_config.json"
    settings = j.loads(config.read_text())
    config.write_text(j.dumps(settings | {"do_sample": True, "repetition_penalty": 5.0, "top_k": 5}))
    prompts = [[{"role": "user", "content": f"question {i}"}] for i in range(3)]
    assert generate_hf(str(altered), prompts, 12, 3) == generate_hf(tiny_model, prompts, 12, 3)


def test_parts_trainer_only_moves_the_push(spider, tiny_model, tmp_path, monkeypatch):
    """Right answers keep their push, wrong ones never get a positive one, and training on it runs."""
    import torch
    from trl import GRPOTrainer

    from scripts import train_grpo
    from sqlrl import parts_trainer

    right, wrong = "```sql\nSELECT count(*) FROM customer\n```", "```sql\nSELECT count(*) FROM orders WHERE id = 1\n```"
    plain, seen = GRPOTrainer._generate_and_score_completions, []

    def fixed(self, inputs):
        out = plain(self, inputs)
        n = len(inputs)
        ids = [self._tokenizer(right if i % 2 else wrong)["input_ids"] + [self._tokenizer.eos_token_id] for i in range(n)]
        width = max(map(len, ids)) + 40  # padding that TRL trims later
        out["completion_ids"] = torch.tensor([x + [self._tokenizer.pad_token_id] * (width - len(x)) for x in ids])
        out["completion_mask"] = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids])
        out["advantages"] = torch.tensor([0.5 if i % 2 else -0.5 for i in range(n)])
        for key in ("old_per_token_logps", "ref_per_token_logps", "sampling_per_token_logps"):
            out.pop(key, None)
        for x in inputs:
            x["gold_sql"] = "SELECT count(*) FROM customer"
        return out

    monkeypatch.setattr(GRPOTrainer, "_generate_and_score_completions", fixed)
    original = parts_trainer.PartsGRPOTrainer._generate_and_score_completions
    monkeypatch.setattr(parts_trainer.PartsGRPOTrainer, "_generate_and_score_completions",
                        lambda self, inputs: seen.append(original(self, inputs)) or seen[-1])
    train_grpo.main(["--reward", "parts", "--model", tiny_model, "--data", str(spider.parent), "--out", str(tmp_path / "p"),
                     "--steps", "1", "--samples", "2", "--questions", "2", "--accumulate", "1", "--max-new-tokens", "8"])
    push, mask = seen[0]["advantages"], seen[0]["completion_mask"].bool()
    assert torch.all(push[1][mask[1]] == 0.5)
    assert push[0].max() < 0 and push[0][mask[0]].unique().numel() == 2
    assert push[0][mask[0]].mean() >= -0.5 - 1e-6
    log = json.loads((tmp_path / "p/log.json").read_text())
    assert log[0]["parts/aimed"] == 1.0


def test_vote_script(spider, tmp_path, capsys):
    from scripts import vote

    def generate(model, prompts, n, temperatures, _):
        return ["SELECT nme FROM customer"] * len(prompts), {t: [["SELECT count(*) FROM customer"] * n for _ in prompts] for t in temperatures}

    out = vote.main(["--name", "m", "--model", "x", "--data", str(spider.parent), "--out", str(tmp_path), "--samples", "3",
                     "--temperatures", "1.0", "1.5", "--save-first"], generate=generate)
    assert out.pop("m") == 0 and json.loads((tmp_path / "val-m.json").read_text())["summary"]["runs"] == 0
    assert set(out) == {"m-vote", "m-fix", "m-vote-t1.5", "m-fix-t1.5"}
    saved = json.loads((tmp_path / "val-m-vote.json").read_text())
    assert saved["summary"]["runs"] == 1.0 and saved["summary"]["accuracy"] == out["m-vote"]
    assert "any answer right" in capsys.readouterr().out
