# An extra 1.9¢ of reward came with larger tail losses

**PPO trained with the innovation adjustment beat the inventory rule on
mean reward in 11 of 12 new fits.** On 10,000 fresh simulated markets, its
average advantage was 1.90¢ per episode. The inventory rule still had the
smallest average loss in the worst 5% among active policies. When all three
trading assumptions became less favorable, staying idle did best.

![Each vertical line connects two PPO models trained with the same seed. The inventory rule has the smallest tail loss among active policies.](replication.svg)

## Why run another experiment?

In the [first study](README.md), all three learners scored below the inventory
rule on average. A [second study](rewards.md) found that PPO improved when
we reduced training noise using probabilities known inside the simulator.
That observation guided the choice of a single learner for this replication.
We fixed the [test design](../experiments/replication-protocol.md) before
training, then used new seeds for both fitting and evaluation.

Each matched pair started with the same training seed and used 1,048,576
decisions. One fit used the binary payout throughout. The other used the
[innovation adjustment](../docs/rewards.md) in training. Every policy was
then frozen and tested on the same actual 0 or 1 simulated outcomes.

## Primary comparison

Dollars per 60-decision episode, with no fees. The penalty equals the sum
of 0.0005 times squared inventory after each fill or no-fill decision.
The last column averages the lowest 5% of individual episode P&Ls, keeping
each fitted policy's losses separate.

| Policy | Reward | Net P&L | Penalty | Fills | Absolute shares at expiry | Worst 5% P&L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Innovation PPO | 0.1612 | 0.2130 | 0.0518 | 21.32 | 0.99 | −1.2850 |
| Inventory rule | 0.1422 | 0.1889 | 0.0467 | 28.70 | 0.68 | −0.6874 |
| Idle | 0 | 0 | 0 | 0 | 0 | 0 |
| Binary PPO | −0.0452 | 0.1852 | 0.2304 | 23.57 | 2.60 | −2.6417 |

The adjusted PPO made about **2.40¢** more in net P&L than inventory and
incurred roughly **0.51¢** more in penalties. Subtracting the two gives
the reward difference, up to rounding. The penalty only discourages carrying
large positions. It places no hard limit on losses near settlement.

### How much does retraining matter?

The two intervals answer different questions. The first varies test markets
with these models held fixed. The second resamples the twelve paired training
seeds as well as the markets. In both cases the same market draw is used for
every policy. [Try the calculation on six observations](../docs/replication.md).

| Difference | Mean | Markets only, 95% | Markets and seeds, 95% |
| --- | ---: | ---: | ---: |
| Innovation PPO − inventory, reward | +0.0190 | [0.0104, 0.0275] | [0.0082, 0.0286] |
| Innovation PPO − inventory, P&L | +0.0240 | [0.0154, 0.0325] | [0.0144, 0.0336] |
| Innovation PPO − binary PPO, reward | +0.2063 | [0.1970, 0.2155] | [0.1327, 0.2808] |
| Innovation PPO − binary PPO, P&L | +0.0278 | [0.0185, 0.0368] | [0.0125, 0.0442] |
| Binary PPO − inventory, reward | −0.1874 | [−0.1987, −0.1760] | [−0.2641, −0.1120] |
| Binary PPO − inventory, P&L | −0.0037 | [−0.0148, 0.0076] | [−0.0212, 0.0131] |

Binary PPO's mean reward ranged from −0.2694 to +0.1468 across seeds. The
adjusted fits ranged from +0.1359 to +0.1707. **Seed 103** missed the
inventory benchmark by 0.63¢. Keeping that fit matters. An algorithm is
something we train again, and an average gain need not appear on the next run.

The intervals use 2,000 bootstrap draws. Twelve training pairs provide
limited information about rare failures. The primary comparison was
innovation PPO minus inventory on mean reward. The other intervals are
descriptive, without adjustment for multiple comparisons.

## When the market changes

Use the first 2,500 test markets and change the stated settings. The first
row is the corresponding subset of the default run. Each entry is mean
reward on the same random seeds. The shocks change what agents observe or
earn, so the policies can produce different actions.

| Condition | Innovation PPO | Inventory rule | Binary PPO | Idle |
| --- | ---: | ---: | ---: | ---: |
| Matched default | 0.1734 | 0.1415 | −0.0175 | 0 |
| Informed fraction 0.80 | −0.0017 | −0.1000 | −0.2228 | 0 |
| Fee $0.005 per share | 0.0664 | −0.0021 | −0.1356 | 0 |
| Signal volatility 0.20 | 0.0727 | 0.0044 | −0.1254 | 0 |
| All three changes | −0.3214 | −0.5427 | −0.5776 | 0 |

Open [the offline fee lab](risk-lab.html) locally to change the fee and inventory
penalty independently. Select **Matched subset** for this comparison.

**Check the fee row.** Innovation PPO averaged 21.3872 fills on this subset.
Each fill was one share. Multiplying by 0.005 gives a cost of 10.69¢,
which explains the decline from 17.34¢ to 6.64¢ within rounding. The
inventory rule traded more often, so the fee consumed more of its reward.

**Try a different ranking.** With all three changes, innovation PPO
outperformed inventory by 22.13¢ in reward. Its mean net P&L was still
**−26.85¢**. Comparing only active policies would hide the value of
declining to trade.

## What we can conclude

The improvement replicated under the specified price, fill and penalty laws.
The adjusted learner traded less often than the inventory rule and carried
more exposure at expiry. Whether that trade-off is desirable depends on
the objective. Neither the simulator's exact conditional probabilities nor
its execution model are available from a public order book. This experiment
establishes no live trading edge.

- [Run the experiment](../docs/replication.md) and [rebuild the figure](../experiments/replication_figure.py).
- [Primary metrics and per-fit results](metrics/replication-default.json) include the matched subset.
- Stress metrics cover [informed takers](metrics/replication-selection.json),
  [fees](metrics/replication-fee.json), [faster signals](metrics/replication-news.json)
  and [all three changes](metrics/replication-combined.json).
