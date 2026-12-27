# How the synthetic market works

A YES share pays one dollar if an event occurs and zero otherwise. The agent
posts prices at which it is willing to buy or sell YES. A wider quote can earn
more per fill, but fewer people reach it. Carrying shares into resolution adds
risk. The experiment asks how the agent should balance these effects.

## Trace one episode

From the project directory, run this with `uv run python` in an interactive
session. Change the action and reset with the same seed to compare decisions
on the same market.

```python
from pmrl.env import MarketEnv
from pmrl.spec import Action, MarketConfig

env = MarketEnv(MarketConfig(steps=5, fee=0.001))
obs, info = env.reset(seed=2)
total = 0.0
risk = 0.0
for _ in range(env.config.steps):
    obs, reward, done, _, info = env.step(Action.JOIN)
    total += reward
    risk += info["penalty"]
    print(info["signed_quantity"], info["fill_price"], info["inventory"], reward)

print("Outcome", info["outcome"])
print("Net dollars", info["equity"], "Reward plus penalties", total + risk)
```

Each decision uses six features in the following order.

| Feature | Meaning |
| --- | --- |
| `mid` | Average of the current best bid and ask |
| `spread` | Ask minus bid, in dollars |
| `inventory_fraction` | Signed YES position divided by the position limit |
| `time_left` | Decisions remaining divided by episode length, initially 1 |
| `mid_change` | Current midpoint minus the last one, initially zero |
| `imbalance` | Bid size minus ask size, divided by total displayed size |

A **bid** buys YES if someone sells to it. An **ask** sells YES if someone buys
from it. A tick is the smallest price increment. Given a 49¢ bid, a 51¢ ask and
a 1¢ tick, the actions produce these prices.

| Action | Maker bid | Maker ask |
| --- | ---: | ---: |
| `IDLE` | — | — |
| `JOIN` | 49¢ | 51¢ |
| `WIDE` | 48¢ | 52¢ |
| `BID` | 49¢ | — |
| `ASK` | — | 51¢ |
| `LEAN_BUY` | 49¢ | 52¢ |
| `LEAN_SELL` | 48¢ | 51¢ |

Quotes expire after one decision. The simulator drops any order that would
take the account past its inventory limit, or quote at or outside 0 and 1.
For example, at +4 with a five-share limit and two-share orders, only the
sell side is available. Each fill executes the full order size.

## What moves the market

The simulator draws the entire path at reset. It samples a hidden binary
outcome `Y` with probability `initial_probability`. Each step brings a noisy
signal of that outcome. With independent standard normal draws `Z` and
`sigma = volatility`, the model uses

```text
signal = sigma * Z + (Y - 0.5) * sigma²
next log odds = current log odds + signal
probability = 1 / (1 + exp(-log odds))
```

Start with `log(p / (1 - p))` for the initial probability `p`. The two Gaussian
signal distributions have opposite means and equal variance, so the signal
itself is the log likelihood ratio for YES versus NO. That makes the updated
probability the posterior given the signals so far. The **displayed** midpoint
rounds this value to the tick grid and leaves room for a bid and ask inside
the price bounds. The spread is two ticks, widening to four ticks with
probability 20% where space permits. Each side independently shows between
one and ten order sizes of depth.

## Who trades against the maker

1. The maker quotes using the current book.
2. With probability `adverse_selection`, an informed taker buys on a positive
   next signal or sells on a negative one. Other takers buy with probability
   `bid_size / (bid_size + ask_size)` and sell otherwise. A zero signal also
   uses this second rule.
3. If the appropriate quote exists, a fill occurs when a pre-drawn uniform
   number in [0, 1) falls below `arrival_rate * exp(-d)`. Here `d` measures how
   many ticks the quote sits behind the best price on that side. At the
   default arrival rate, the threshold is 65% at the best price and about
   24% one tick back. There is at most one fill per step.
4. The next book is revealed. At the end of the last interval, the outcome
   becomes public and all positions settle.

This ordering creates **adverse selection**. A maker who sells just before a
price rise forgoes some of the value of the shares sold. To measure the
immediate effect, compute `signed_quantity * (next_mid - mid)` for each fill.
A negative value means the price moved against the new position.

A fixed seed pairs the books, outcome, taker directions and uniform draws
across policies. For the same side, a fill one tick back would also have
filled a valid quote at the best price. The maker has no market impact.
Repeated resets without a seed advance the random stream.

## Cash, inventory and reward

A purchase of `q` shares at price `x` adds `q` to inventory and subtracts
`q * x + abs(q) * fee` from cash. A sale uses a negative `q`. The fee is in
dollars per share. A negative position represents a short exposure with
assumed collateral. The model has no separate margin account.

```text
equity = cash + inventory * mark
penalty = risk_penalty * inventory_after_fills²
reward = equity_after - equity_before - penalty
```

Suppose the account starts flat, buys one YES share at 49¢, pays a 0.1¢ fee,
and the midpoint falls to 47¢. Cash is −49.1¢ and the position is worth 47¢.
Net equity is −2.1¢. The default inventory penalty costs another 0.05¢ of
reward, giving −2.15¢. The penalty affects the learning objective only.

The final mark is the binary outcome. A long share receives the payout and a
short share owes it. The last penalty uses the position immediately before
settlement, which is also reported in `info["inventory"]`. The final
observation and ledger show a flat account. Summing all rewards and adding
back all penalties recovers final dollar equity, including fees, to rounding.

## What to test next

Hold seeds fixed and compare `adverse_selection=0` with `adverse_selection=1`.
Measure fill count, the signed price move after fills, net dollars and total
reward separately. Then vary the inventory penalty. How often does the agent
carry a position into settlement?

These are assumptions for a controlled learning experiment. They omit queue
priority, partial fills, latency, cancellations by other traders and exchange
fee schedules. Historical replay shares the action mapping and accounting,
but uses its own fill rule. Treat both as scenarios with uncertain fills.

The implementation lives in [env.py](../src/pmrl/env.py) and
[market.py](../src/pmrl/market.py). The [interface guide](contracts.md)
lists the per-step reporting fields.
