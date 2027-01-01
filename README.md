# Text-to-SQL with SFT and GRPO

[![tests](https://github.com/Aayush-Jain01/sql-grpo/actions/workflows/tests.yml/badge.svg)](https://github.com/Aayush-Jain01/sql-grpo/actions/workflows/tests.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush-Jain01/sql-grpo/blob/main/notebooks/colab.ipynb)

Fine-tunes [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) to turn English questions into SQL, using supervised fine-tuning (SFT) and then reinforcement learning (GRPO). The reward comes from **running the generated query** and checking its rows.

**[Try the demo](https://aayushjain1098--sql-grpo-demo-web.us-east.modal.run/):** ask a database a question in English. The examples answer at once; a new question may take about a minute while the model wakes up.

**In short:** accuracy on unseen databases rose from **65.1% to 77.8%**, on under $30 of cloud GPU time plus a free Colab T4. SFT and voting on query results gave most of the gain. Three more detailed rewards did not reliably beat a plain right-or-wrong one.

## Results

<!-- results:start -->
Test set: 1,034 questions on 20 databases never used for training or tuning, run once after every choice was made.

| Model | One answer | With voting |
|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct, untrained | 65.1% | 72.3% |
| + SFT | 73.4% | 76.5% |
| + SFT + GRPO (binary reward) | **75.0%** | **77.8%** |

| Comparison | Gain in points (95% interval) | p |
|---|---|---|
| Untrained → full system | +12.7 (+10.2 to +15.3) | <0.001 |
| Untrained → SFT | +8.3 (+5.6 to +10.9) | <0.001 |
| SFT → GRPO, one answer | +1.6 (-0.3 to +3.5) | 0.11 |
| SFT → GRPO, with voting | +1.3 (-0.6 to +3.0) | 0.20 |
<!-- results:end -->

**Which reward is best?** All four started from the same SFT model and trained on the same questions.

| Reward | Validation, 600 steps | Validation, 800 steps | Test, 800 steps |
|---|---|---|---|
| Binary | 77.3% | 78.3% | 74.9% |
| Shaped | 77.2% | - | - |
| Near | 77.0% | 77.7% | 75.5% |
| Parts | 77.6% | 77.7% | 76.8% |

## What I learned

- **Voting does much of what GRPO does.** On validation, GRPO led SFT by about 4 points with one answer and by 1 with voting. SFT often had a right answer among its samples but did not put it first. GRPO mostly taught the model to give its best answer the first time, which matters when only one query is affordable.
- **The reward was not the bottleneck.** GRPO learns only when answers to the same question score differently. The share of questions where all 8 scored the same rose from about 40% to 80%, and accuracy went flat, whichever reward was used.
- **Parts is inconclusive.** It was 0.6 points behind binary on validation and 1.9 ahead on test. The final model was fixed before the test, so it stays binary.
- **Validation was optimistic.** GRPO's gain over SFT was about 4 points on validation and 1.6 on test, which is why the test set was held back.
- **What is left is finding the right data.** On validation, over half of the final model's mistakes used the wrong table or column in a database it had not seen.

**Limits.** Each reward was trained once, so differences under about 2 points are not reliable. Spider is public, so the original Qwen model may have seen parts of it. That affects every row, not just the trained ones.

## How it works

1. **Baseline:** the untouched model on unseen databases.
2. **SFT:** LoRA fine-tuning on Spider's question and SQL pairs.
3. **GRPO:** the model writes 8 queries per question. Each one is run, and queries that beat the group's average become more likely.

4. **Voting:** at answer time, the model writes 9 queries. Those that crash are dropped, and the most common result wins. It never sees the reference answer. A cheaper version samples again only when the first query crashes or returns nothing, and scores 77.3%.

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
- **Rules set in advance.** The steps to compare at, the size of a win and the final model were decided before seeing the scores.
- **Partial credit keeps its size.** TRL divides rewards by their spread within each question, so when all 8 answers are wrong, 0.02 against 0 counts for more than a correct answer. That scaling is off for every reward compared above.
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
modal run --detach launch/modal_app.py::grpo --reward binary --steps 1200       # saved as grpo-binary-hard
modal run --detach launch/modal_app.py::grpo --reward shaped                    # saved as grpo-shaped-hard
modal run launch/modal_app.py::curve --name grpo-shaped-hard                    # validation score of each checkpoint
modal run launch/modal_app.py::vote --name grpo-binary-hard                     # validation score with voting
modal run launch/modal_app.py::final_test                                       # once, at the end
modal volume get sql-grpo results . --force && python scripts/report.py --readme none
```

Every training command takes `--minutes` and stops with a checkpoint when time is up. The same command resumes it.

**Demo:** `modal deploy launch/serve.py` prints the address of a page where you ask a question and see the SQL, its result, and the tables and columns it read. Everything switches off when idle, and a daily limit caps the cost.

**Tests:** `pip install -r requirements.txt torch pytest fastapi httpx && python -m pytest`

## Layout

```
sqlrl/       safe SQL execution, prompts, rewards, data splits
scripts/     train_sft, find_hard, train_grpo, evaluate, vote, compare, mistakes, report, plot_training
demo/        the demo page, its web server and the answering logic
launch/      Modal launchers for training and the demo
notebooks/   Colab launcher
tests/       unit tests and a full run with a tiny random model
```

Data: [Spider](https://yale-lily.github.io/spider) (Yu et al., 2018), CC BY-SA 4.0. Not included in this repo.
