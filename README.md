# Text-to-SQL with SFT and GRPO

[![tests](https://github.com/Aayush-Jain01/sql-grpo/actions/workflows/tests.yml/badge.svg)](https://github.com/Aayush-Jain01/sql-grpo/actions/workflows/tests.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush-Jain01/sql-grpo/blob/main/notebooks/colab.ipynb)

Fine-tunes [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) to turn English questions into SQL, using supervised fine-tuning (SFT) and then reinforcement learning (GRPO). The reward comes from **running the generated query** and checking its rows.

**The question:** starting from the same SFT model, does partial credit for almost-right queries (a *shaped* reward) beat an all-or-nothing reward?

## Results

<!-- results:start -->
No runs yet. `python scripts/report.py` fills this in from `results/`.
<!-- results:end -->

## How it works

1. **Baseline:** the untouched model on unseen databases.
2. **SFT:** LoRA fine-tuning on Spider's question and SQL pairs.
3. **GRPO:** the model writes 8 queries per question. Each one is run, and queries that beat the group's average become more likely.

| Reward | Right rows | Otherwise |
|---|---|---|
| Binary | 1 | 0 |
| Near | 1 | up to 0.4 for one mistake, about half as much for each further mistake |
| Parts | 1 | 0, but the push against the query is aimed at its wrong parts |
| Shaped | 1 | up to 0.4: reading the right tables and columns (0.3, even if the query crashes), then returning the right output columns (0.1, scaled by the first part) |

## Design choices

- **The prompt shows real values.** Each text column lists a few stored values, because baseline mistakes included filtering on `Illinois` where the data says `IL`.
- **Model-written SQL is untrusted.** Queries run read-only, SELECT only, with limits on time, rows and value size.
- **The reward follows the mistakes.** `mistakes.py` sorts every wrong validation answer. After binary GRPO, 172 of 280 read the wrong tables or columns, so that is what most of the partial credit is for.
- **Counting mistakes instead of measuring overlap.** The shaped reward tied with binary. Most of its wrong answers scored about the same, so it seldom said which was closer. The near reward compares the pieces of the query (tables, columns, joins, filters, grouping) and drops by about half with each mistake.
- **Part-by-part credit that is hard to game.** The parts version splits a wrong query into tables, columns, conditions and so on, compares it with the closest right query, and moves the push onto the parts that differ. Accuracy alone decides whether an answer is good. No part of a wrong answer is ever rewarded, and if the wrong part can't be found the push is spread evenly, as in plain GRPO. Inspired by clause-level rewards in [EXPO-SQL](https://aclanthology.org/2026.findings-acl.1107.pdf).
- **Lucky answers are rare.** Small tables can let a wrong query return the right rows, so `mistakes.py` reruns right answers on three smaller copies of each database. On validation, 12 of 887 failed, and several of those were debatable, so the reward ignores this.
- **Hard questions only.** In the first run, most questions soon gave 8 identical rewards, which teaches nothing. `find_hard.py` drops training questions the SFT model always gets right.
- **Partial credit keeps its size.** TRL divides rewards by their spread within each question, so when all 8 answers are wrong, 0.02 against 0 counts for more than a correct answer. That scaling is off for both rewards.
- **A loophole closed before training.** `SELECT 1` earned partial credit whenever a count happened to be 1. Column credit now depends on reading the right data, and tests cover lazy queries.
- **No free points.** Some questions have an empty table as the right answer, so any query returning nothing would score 1. These are removed from GRPO training.
- **Reward is not the metric.** True accuracy is logged beside the reward, to show when the model games the partial credit.
- **No leakage.** Training, validation and test use different databases. Tuning uses validation only, and Spider's dev set is the test set.
- **Paired comparisons.** Models are compared on the same questions, with a bootstrap interval and McNemar's test.

Accuracy here compares results on one database per question, ignoring column order. It is not Spider's official test-suite metric, so don't compare it directly with the leaderboard.

## Run it

**Free Colab (T4):** open `notebooks/colab.ipynb` for the baseline, SFT and a short GRPO test.

**Modal:** the full runs.

```bash
pip install modal && modal setup
modal run launch/modal_app.py::prepare
modal run launch/modal_app.py::evaluate --name base
modal run --detach launch/modal_app.py::sft --max-steps 10 --out sft-pilot      # check it works
modal run --detach launch/modal_app.py::sft
modal run --detach launch/modal_app.py::grpo --reward binary --steps 20 --out grpo-pilot
modal run launch/modal_app.py::find_hard
modal run --detach launch/modal_app.py::grpo --reward binary                    # saved as grpo-binary-hard
modal run --detach launch/modal_app.py::grpo --reward shaped                    # saved as grpo-shaped-hard
modal run launch/modal_app.py::curve --name grpo-shaped-hard                    # validation score of each checkpoint
modal run launch/modal_app.py::evaluate --name grpo-shaped-hard --split test    # once, at the end, for each model
modal volume get sql-grpo results . --force && python scripts/report.py
```

Every training command takes `--minutes` and stops with a checkpoint when time is up. The same command resumes it.

**Tests:** `pip install -r requirements.txt torch pytest && python -m pytest`

## Layout

```
sqlrl/       safe SQL execution, prompts, rewards, data splits
scripts/     train_sft, find_hard, train_grpo, evaluate, vote, compare, mistakes, report, plot_training
launch/      Modal launcher
notebooks/   Colab launcher
tests/       unit tests and a full run with a tiny random model
```

Data: [Spider](https://yale-lily.github.io/spider) (Yu et al., 2018), CC BY-SA 4.0. Not included in this repo.
