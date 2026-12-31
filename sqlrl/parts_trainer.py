"""GRPOTrainer that gives each token its own push. See blame.py for how the pushes are chosen."""
from __future__ import annotations

import torch
from trl import GRPOTrainer

from .blame import weights
from .prompts import extract_sql


class PartsGRPOTrainer(GRPOTrainer):
    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        push, mask, ids = out["advantages"], out["completion_mask"], out["completion_ids"]
        texts, tokens = [], []
        for row, m in zip(ids.tolist(), mask.sum(dim=1).tolist()):
            row = row[: int(m)]
            texts.append(self._tokenizer.decode(row, skip_special_tokens=True, clean_up_tokenization_spaces=False))
            tokens.append([self._tokenizer.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                           for i in row])
        right = {}  # the group's own right answers count as references too: they may be written another way
        for x, text, p in zip(inputs, texts, push.tolist()):
            if p > 0:
                right.setdefault((x["db_path"], x["gold_sql"]), []).append(extract_sql(text))
        table = torch.ones_like(ids, dtype=push.dtype)
        aimed = wrong = 0
        for i, (x, text, p) in enumerate(zip(inputs, texts, push.tolist())):
            if p >= 0:
                continue
            w = weights(tokens[i], text, [x["gold_sql"], *right.get((x["db_path"], x["gold_sql"]), [])], x["db_path"])
            table[i, : len(w)] = torch.tensor(w, dtype=push.dtype, device=push.device)
            wrong += 1
            aimed += len(set(w)) > 1
        if wrong:
            self._metrics["train" if self.model.training else "eval"]["parts/aimed"].append(aimed / wrong)
        out["advantages"] = push.unsqueeze(1) * table
        return out

    def _compute_loss(self, model, inputs):
        # TRL trims padding columns from each batch, but not from the advantages
        if inputs["advantages"].dim() == 2:
            inputs = {**inputs, "advantages": inputs["advantages"][:, : inputs["completion_ids"].size(1)]}
        return super()._compute_loss(model, inputs)
