# Follow one bid from fill to Q-value

A YES share pays 100¢ if an event happens and 0¢ otherwise. The highest offer to buy (bid) is 48¢. The lowest offer to sell (ask) is 52¢. You join the bid, offering to buy one share at 48¢. A seller accepts. This trade is called a **fill**.

## 1. Was 48¢ a good price?

Try this on paper. You pay a 1¢ fee per share traded. If you hold until settlement, what do you earn on YES? On NO? How often must YES happen to break even?

<details>
<summary>Check the payoffs</summary>

You spent 49¢. A YES earns 51¢ and a NO loses 49¢. If the chance of YES **given a fill** is *p*, the expected profit per fill is

```text
p × 51¢ + (1 − p) × (−49¢) = 100¢ × p − 49¢
```

Break-even is 49%. At 56% you expect +7¢ per fill. The 50¢ midpoint is halfway between the bid and ask. The probability of YES after a fill can differ from that midpoint.

</details>

**Try a different market.** Half your bids fill. Among those fills, YES happens only 46% of the time. What is the expected profit per bid submitted, including misses?

<details>
<summary>Check the denominator</summary>

Each fill earns 46¢ − 49¢ = −3¢ on average. A miss costs zero in this example. Half of −3¢ is **−1.5¢ per bid**. A seller with bad news might be especially eager to trade with you. This is one way adverse selection can arise.

</details>

## 2. Where did the money go?

Start with zero cash and zero shares. After the same 48¢ buy, your **inventory** is one YES share. The next bid and ask are 50¢ and 54¢. You post an ask at 54¢ and sell just before settlement.

Use these rules, with costs set high to make the arithmetic easy.

- Each fill costs 1¢ per share, deducted from cash.
- Equity is cash plus shares times the current midpoint. At settlement, use the binary payout instead of the midpoint.
- Each step's reward is the change in equity minus **1¢ × shares²**. Count the shares after fills and before settlement. This penalty changes the score but leaves cash alone.

**Try it.** Fill in the last two rows on paper. How can the first reward be positive while cash is negative?

| After | Cash | Shares | Equity | Penalty | Reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Start | 0¢ | 0 | 0¢ | 0¢ | — |
| Buy at 48¢, mark at 52¢ | ? | 1 | ? | ? | ? |
| Sell at 54¢, settle | ? | 0 | ? | ? | ? |

<details>
<summary>Balance the account</summary>

| After | Cash | Shares | Equity | Penalty | Reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Buy | −49¢ | 1 | +3¢ | 1¢ | +2¢ |
| Sell | +4¢ | 0 | +4¢ | 0¢ | +1¢ |

You own a share marked at 52¢ against a cash balance of −49¢. Selling adds 53¢ in cash and removes that share. Only 1¢ of the profit is new on the second step. The 6¢ price gain less two fees leaves 4¢ of profit. Check that total reward plus penalties agrees (3¢ + 1¢ = 4¢).

</details>

**What if nobody takes the ask and the contract resolves NO?** Predict the final equity and the *second* reward before running the code.

<details>
<summary>Work through a missed exit</summary>

The share pays zero. Final equity is −49¢, down 52¢ from +3¢. You still held one share going into settlement, so the second reward is **−53¢**. Total reward is −51¢. Adding back the two 1¢ penalties gives −49¢.

</details>

### Check with the project ledger

Start `uv run python` from the [project root](../../README.md). Paste each block separately and press Enter on a blank line after each loop. The code takes dollars and prints cents. We supply the fills.

```python
from pmrl.market import Ledger
from pmrl.spec import MarketConfig

cfg = MarketConfig(steps=2, fee=0.01, risk_penalty=0.01)
for sold, outcome in [(True, 1), (False, 0)]:
    ledger = Ledger()
    ledger.fill(+1, 0.48, cfg.fee)
    marked = ledger.equity(0.52)
    first = marked - cfg.risk_penalty * ledger.inventory**2
    if sold:
        ledger.fill(-1, 0.54, cfg.fee)
    penalty = cfg.risk_penalty * ledger.inventory**2  # settle() clears inventory
    final = ledger.settle(outcome)
    second = final - marked - penalty
    print(sold, [round(100 * x) for x in (final, first, second)])
```

You should see `True [4, 2, 1]` and `False [-49, 2, -53]`. Try `(False, 1)` as a third case. The share pays 100¢, giving `[51, 2, 47]`.

## 3. What does the agent learn?

A **state** summarizes what the agent knows when it acts. A **Q-value** estimates the total discounted reward from taking an action and then making the best choices it can. The discount γ controls how much future rewards count.

The **Bellman optimality equation** averages the immediate reward plus the discounted best continuation over possible next events. **Q-learning** takes a step toward that value using one observed event.

**Try it.** Suppose you keep the share marked at 52¢ for the final step. You estimate a 56% chance of YES. What is the expected reward for holding? What target does Q-learning see on a NO?

<details>
<summary>Compare an expectation with a sample</summary>

YES earns 100¢ − 52¢ − 1¢ = 47¢ this step. NO earns 0¢ − 52¢ − 1¢ = −53¢. Averaging gives 0.56 × 47¢ + 0.44 × (−53¢) = **3¢**. A single NO gives a target of **−53¢**. Both calculations use the same payoffs.

</details>

### Update two estimates

```text
continuation = highest Q in the next state, or 0 at settlement
target       = reward + γ × continuation
new Q        = old Q + α × (target − old Q)
```

Return to the successful sale. Use γ = 1 and a learning rate α = ½ for practice. Start with two nonzero estimates.

| State | Action | Old Q | Observed reward |
| --- | --- | ---: | ---: |
| 0 · flat | BID | 1¢ | +2¢ |
| 1 · holding one share | ASK | 3¢ | +1¢ |

**Try it.** Update BID first, then ASK. Why does the first target differ from the 3¢ you actually earned in rewards?

<details>
<summary>Check both updates</summary>

1. BID gets a target of 2¢ + 3¢ = 5¢. Move halfway from 1¢ to 5¢ to get **3¢**. The target used an estimate of the future sale.
2. The market settles after ASK. Its target is just 1¢. Move halfway from 3¢ to 1¢ to get **2¢**. The realized last reward was smaller than the estimate.

The BID entry stays at 3¢ until you update it again.

</details>

Use one row per state and one column per action. Give the terminal row 99¢ to check that settlement cuts off future rewards. The update changes the table in place and returns the error (target minus old Q).

```python
import numpy as np
from pmrl.agents.tabular import update
from pmrl.spec import Action

q = np.zeros((3, len(Action)))
q[0, Action.BID] = 0.01
q[1, Action.ASK] = 0.03
q[2, :] = 0.99
for s, action, reward in [(0, Action.BID, 0.02), (1, Action.ASK, 0.01)]:
    error = update(q, (s,), action, reward, (s + 1,), terminated=(s == 1), alpha=0.5, gamma=1)
    print(action.name, round(100 * q[s, action], 2))
```

Expect `BID 3.0` and `ASK 2.0`. Try γ = ½ with a fresh table. The BID target becomes 3.5¢ and the estimate becomes 2.25¢. ASK still ends at 2¢.

**Next** · [Test a learned policy on unseen episodes](investigate.md)

For the project defaults, see [how training updates the Q-table](../algorithms.md) and [how the simulator tracks inventory](../simulator.md).
