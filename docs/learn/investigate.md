# Does the learned policy beat a simple rule?

[Back to the hand calculations](README.md)

A **policy** maps what the agent sees to an action. An **episode** is one simulated market from opening to settlement. Compare a learned policy with a rule that steers inventory back toward zero.

## 1. Spot the cherry-pick

Here is the two-step trade from the first lab, this time using the simulator. Each seed selects a repeatable market path. Run this in `uv run python` from the project root.

```python
from pmrl.env import MarketEnv
from pmrl.spec import Action, MarketConfig

env = MarketEnv(MarketConfig(steps=2, fee=0.01, risk_penalty=0.01))
for seed in (7604, 2976, 1611):
    _ = env.reset(seed=seed)
    _, first, _, _, _ = env.step(Action.BID)
    _, second, _, _, info = env.step(Action.ASK)
    cents = [round(100 * x) for x in (info["equity"], first + second)]
    print(seed, info["fills"], info["outcome"], cents)
```

**Try it.** Each line shows the seed, whether the ask filled, the outcome, and `[profit, total reward]` in cents. Which path made the most money? Would averaging the three give a fair estimate of this policy's performance?

<details>
<summary>Explain the three endings</summary>

| Seed | What happened | Profit | Total reward |
| ---: | --- | ---: | ---: |
| 7604 | Sold before settlement | +4¢ | +3¢ |
| 2976 | Missed the sale, NO | −49¢ | −51¢ |
| 1611 | Missed the sale, YES | +51¢ | +49¢ |

The largest profit came from **failing to sell**. We chose seeds to illustrate three endings. Averaging them skips all missed bids and gives each ending equal weight regardless of its frequency.

</details>

## 2. Choose the scoring rule before testing

Our question is whether Q-learning earns **higher mean total reward per episode** than the inventory rule. Profit and loss (P&L), fills and average absolute inventory help explain the score. An idle policy earns zero and gives us a second comparison.

[The experiment](investigate.py) uses 32 decisions per episode, a 0.1¢ fee per filled share and a penalty of 0.05¢ × shares² per step. Each policy faces the same market paths within a comparison. Its own actions determine which orders fill.

| Stage | What to do |
| --- | --- |
| Train | Fit two Q-tables with the same starting seed, 73. Give one 2,048 decisions and the other 8,192. |
| Validate | Compare on 128 fresh seeds, 731,000–731,127. Choose the Q-table with higher mean reward. Break exact ties in favor of the shorter run. |
| Test | Compare only that Q-table and the controls on 512 new seeds, 732,000–732,511. |

Exit Python with `exit()`. Run the validation stage in your terminal.

```sh
uv run python docs/learn/investigate.py
```

**Try it.** Pick the table by the stated rule. Which policy earned the most P&L? Why can it lose on reward?

<details>
<summary>Read the validation results</summary>

The reference run selects `q-2048` over `q-8192` on reward (5.97¢ versus 4.45¢). The shorter run also earns the highest P&L at 16.48¢. It carries 2.15 shares on average in absolute terms, versus 0.94 for the inventory rule. Its 10.50¢ mean penalty pulls its reward below the rule's 8.29¢. Figures are rounded.

</details>

## 3. Freeze the choice and test it

Write down the selected table and the sign you expect for **Q reward minus inventory-rule reward**. With the settings unchanged, this command reproduces the selection and then runs the test.

```sh
uv run python docs/learn/investigate.py --test
```

For each seed, subtract the inventory rule's reward from the learner's. A **paired bootstrap** repeatedly samples 512 of these differences with replacement and averages each batch. The printed interval covers the middle 95% of those averages.

**Try it.** Does the interval exclude zero? Can you conclude that the learner wins? Can you conclude the policies are equal?

<details>
<summary>Interpret the held-out comparison</summary>

In the reference run, `q-2048` earns +3.89¢ mean P&L but −6.54¢ mean reward. The inventory rule earns +3.32¢ mean reward. The paired difference is **−9.86¢** with a 95% interval from −21.69¢ to +1.86¢.

The learner trails on this sample. The interval includes zero, so the direction is uncertain. Equality is also unproven. This interval reflects variation across simulated episodes with these fitted policies. Retraining with other seeds introduces another source of variation.

</details>

## 4. Catch leakage

**Try it.** You decide at 10:00:04. Which inputs can the policy use?

1. A bid received locally at 10:00:03.
2. A quote stamped 10:00:02 at its source but received at 10:00:05.
3. The current spread divided by the average spread over the entire day.
4. The market's eventual YES or NO result.

<details>
<summary>Repair the feature list</summary>

Only the first was available. The second arrived late. For the third, use a running average through decision time. The fourth can score settlement afterward. Keep it out of the policy's observations.

Check the order of calls in [`run_episode`](../../src/pmrl/evaluation.py). The policy chooses using the current state. Only then does `env.step` return the reward and details of what happened. Feeding any of those details back into the same decision would leak future information.

For [recorded data](../replay.md), split whole events chronologically. Keep related contracts together, drop windows that cross a split and fit any scaling on training data alone. Exclude training labels whose outcomes were still unknown at the cutoff.

</details>

If you change the model after reading the test result, those test seeds have become part of development. Choose a fresh, untouched set before judging the revision. Keep claims limited to the simulator and conditions you tested.
