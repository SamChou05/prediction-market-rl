# Your first hour in the lab

Start with a question you can answer by looking at one decision. Work through
the exercises in order. No prior knowledge of neural networks is required.

## 0–10 minutes · Follow one order

Run the [quick start](../../README.md) and open the generated episode page.
If your checkout already has a `runs/lesson` directory, open the saved page or
use a new output name. Choose **Idle**, then **Fixed**. Move the slider to the
first trade. Write down the bid, ask, price paid and position before looking
at the next step. Which direction of price change helps you now?

[Work through a fill by hand](README.md). By the end you should be able to
explain why cash can fall while equity rises.

## 10–20 minutes · Explain the state and action

Find `observe` and `quotes` in [market.py](../../src/pmrl/market.py).
The agent sees six numbers and picks one of seven quote instructions. What
stops it from buying a sixth share? At the limit, do `JOIN` and `ASK` produce
the same orders? Check your answer on both sides of zero.

## 20–35 minutes · Do the update yourself

An agent thinks a bid is worth 3¢. The current reward is −1¢ and its best
next action is estimated at 6¢. Use a learning rate of 0.25 and a discount
of 0.9. Compute the updated bid value. Now suppose this is the final step.

<details>
<summary>Compare your answer</summary>

The nonterminal target is −1 + 0.9 × 6 = 4.4¢. A quarter of the way from 3¢
to 4.4¢ gives **3.35¢**. At the terminal step the target is −1¢. There is no
future action, so the result is **2¢**. The terminal reward must already
include settlement. Find the matching branch in
[tabular.update](../../src/pmrl/agents/tabular.py).

</details>

## 35–50 minutes · Test one hypothesis

Try the following question. Does charging half a cent for every filled share
change how much money a frozen strategy makes? Predict the difference before
running the commands from the project root.

```bash
echo '{"fee": 0.005}' > runs/fee.json
uv run --locked pmrl evaluate --model runs/lesson/q.json --episodes 300 --out runs/free
uv run --locked pmrl evaluate --model runs/lesson/q.json --episodes 300 --config runs/fee.json --out runs/paid
```

<details>
<summary>Why should the answer be exact?</summary>

A frozen policy sees prices, time, inventory, recent price change and depth
imbalance. Neither fees nor cash are inputs. It acts identically on each
paired path, so its net P&L must fall by the per-share fee times the number
of shares filled. With one share per fill, multiply the original mean fills
by 0.005. Allow for rounding in the printed table. Compare the precise values
in `summary.json` if needed.

</details>

## 50–60 minutes · Decide what you trust

Record the training seed, evaluation range, hypothesis and result. Separate
changes to the **environment** from changes to the **policy**. Changing the fee
in evaluation measures the cost of trading. Training a new agent in the higher
fee environment asks whether it can adapt.

Next, [compare two training budgets](investigate.md). If you are interested
in the math, [solve a small version exactly](../oracle.md). For a question
about data quality, [test whether a delayed quote would still have filled](../field-method.md).
