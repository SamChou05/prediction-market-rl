# Solve a two-step market by hand

Suppose every fill earns a positive expected spread. Could it still make sense
to quote farther away and **reduce** the chance of a fill?

The [Bellman oracle](../src/pmrl/oracle.py) knows the probabilities in a small
version of the [simulator](simulator.md). It sees the same observation as the
learner. It has no access to the simulator's random draws, future prices, next
order or outcome. This gives us an exact benchmark for **expected total reward**
when the following assumptions hold.

- The initial YES probability is 50%, volatility is zero and the tick is 1¢.
- The midpoint stays at 50¢. The final payout is still either 0¢ or 100¢.
- The book has a 2¢ spread with probability 80% and a 4¢ spread with
  probability 20%. Each side independently displays 1 to 10 order sizes.
- Every signal is zero. The simulator uses its noise-order rule even when
  `adverse_selection` is positive. The taker buys with probability
  `bid_size / (bid_size + ask_size)`.

## The cost of using up inventory capacity

Take two decisions, a one-share inventory limit, one-share orders, no fees,
no penalty and `arrival_rate=1`. A quote at the best price always fills if the
taker trades on that side. A quote one tick back fills with probability
`1/e ≈ 0.368` given that side.

**Last decision.** Starting flat, joining both sides earns 1¢ on a tight book
or 2¢ on a wide book, measured against the midpoint. One tick back earns less
in expectation on either book. Before seeing the spread, the best expected
reward is `0.8 × 1¢ + 0.2 × 2¢ = 1.2¢`. At either inventory limit only the
exit side is available. By symmetry, the taker trades on that side half the
time on average. Expected reward falls to 0.6¢.

**First decision.** A fill today costs 0.6¢ of tomorrow's expected reward.
Subtract that cost from each possible fill before multiplying by the chance
of execution. The increments below are relative to waiting and keeping the
full 1.2¢ of future value.

| Current spread | JOIN | WIDE | Best action |
| --- | ---: | ---: | --- |
| 2¢ | 1¢ − 0.6¢ = 0.4¢ | (2¢ − 0.6¢) / e ≈ 0.515¢ | WIDE |
| 4¢ | 2¢ − 0.6¢ = 1.4¢ | (3¢ − 0.6¢) / e ≈ 0.883¢ | JOIN |

The same comparison holds for each side independently, so leaning to one
side cannot improve this result. Before the first book arrives, the optimal
expected episode reward is **1.892025¢**.

```text
1.2¢ + 0.8 × (1.4¢ / e) + 0.2 × 1.4¢ ≈ 1.892025¢
```

## Check the numbers

Run this from the project root. The API returns dollars. The example converts
them to cents for comparison with the table.

```bash
uv run python - <<'PY'
import numpy as np
from pmrl.oracle import BellmanOracle
from pmrl.spec import Action, MarketConfig

cfg = MarketConfig(steps=2, max_inventory=1, volatility=0, arrival_rate=1, risk_penalty=0)
policy = BellmanOracle(cfg)
print("Expected cents", 100 * policy.expected_reward)
for left in (1.0, 0.5):
    for spread in (0.02, 0.04):
        obs = np.array([0.5, spread, 0, left, 0, 0], dtype=np.float32)
        action = Action(policy.act(obs))
        cents = 100 * policy.action_values(obs)[action]
        print(left, spread, action.name, round(cents, 6))
PY
```

The first two actions should be WIDE and JOIN. With one decision remaining
both should be JOIN. Change `max_inventory` to 2. Can a single first fill
still prevent you from quoting both sides on the last step?

## The Bellman equation

Let `V(k, q)` be expected reward with `k` decisions left and inventory `q`,
**before** seeing the book. This is `policy.value(k, q)`. Set `V(0, q) = 0`
because settlement adds `q × (outcome − 0.5)` relative to the current mark.
The outcome is independent of the complete trading history in this model, so
that term has zero conditional mean even when a policy chooses its inventory.

After seeing a book, consider a particular action. Enumerate possible signed
fills `z` (buy, sell or no fill) at price `x`. For each side, multiply the
probability of the matching taker direction by `arrival_rate × exp(-ticks_back)`.
A disabled side has zero chance of execution. The remaining probability goes
to no fill. For no fill set `z = 0` and the trading gain to zero.

```text
gain(z) = z × (0.50 − x) − |z| × fee
Q(book, action) = E[gain(z) − risk_penalty × (q + z)² + V(k − 1, q + z)]
V(k, q) = E_book[max_action Q(book, action)]
```

The inner expectation averages over unknown trades. The maker can choose an
action after observing the book, so **maximize before averaging over books**.
The implementation checks both spreads and all 100 equally likely depth pairs,
including repeated imbalance ratios. It uses the same inventory limits and
price rules as the environment. No discount applies.

## Compare with sampled episodes

The following experiment includes fees, risk costs and a larger position limit.
It compares both policies on the same 2,048 seeds.

```bash
uv run python - <<'PY'
from math import sqrt
from statistics import mean, stdev
from pmrl.agents import baseline
from pmrl.evaluation import evaluate
from pmrl.oracle import BellmanOracle
from pmrl.spec import MarketConfig

cfg = MarketConfig(volatility=0, steps=8, max_inventory=2, risk_penalty=0.004, fee=0.005)
oracle = BellmanOracle(cfg)
print("Optimal expected reward in dollars", oracle.expected_reward)
runs = evaluate({"oracle": oracle, "fixed": baseline("fixed")}, cfg, range(2048))
for name, episodes in runs.items():
    raw = [e.reward for e in episodes]
    adjusted = [e.reward - e.settlement_change for e in episodes]
    for label, sample in [("raw", raw), ("without settlement noise", adjusted)]:
        print(name, label, "mean", mean(sample), "SE", stdev(sample) / sqrt(len(sample)))
PY
```

The exact expected reward is about **$0.016158**. Individual episodes can
exceed this value or lose money. Compare the distance from the simulated
oracle mean to the exact value in units of the reported standard error.
Removing the independent settlement change from the measured reward gives
a less noisy estimate in this particular model. Keep the full reward when
evaluating markets where the trading history conveys information about the
outcome.

The oracle applies only to this fixed-price model. Use the same configuration
for the policy and the simulator. Its value gives no bound on a policy in the
default moving market or a public book replay.
