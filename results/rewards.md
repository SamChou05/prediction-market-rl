# What changes when the agent learns from less noisy rewards?

**At the planned 131,072-step comparison, all 15 matched fits improved
their mean test reward with innovation training.** Q-learning mostly
improved by reducing inventory risk. PPO also improved mean simulated
profit. Every test episode still paid either $0 or $1 per share.

The [first experiment](README.md) found that ordinary training lost to a
simple inventory rule on risk-adjusted reward. An important question for
a learner is whether settlement noise makes it hard to tell a good action
from a lucky payout. This experiment isolates one change to training.

- **Binary** passes the actual payout to the learner.
- **Posterior** replaces the payout in the training reward with the simulator's
  exact final probability. The actual cash ledger still settles normally.
- **Innovation** also removes the unpredictable change in value on shares
  held before the current trade. Newly filled shares stay exposed to the
  price move. Otherwise we would hide a real cost of trading with an
  informed counterparty. [Work through a 49¢ purchase](../docs/rewards.md).

## Where did the improvement come from?

The table uses dollars per simulated episode. Five fits per row faced the
same 2,000 held-out markets. The tail column averages the worst 500 of the
10,000 individual fit and market combinations. Seed range shows the smallest
and largest mean reward across the five fits.

| Agent | Training signal | Reward | Net P&L | Inventory penalty | Worst 5% P&L | Seed range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q-learning | Binary | 0.068 | 0.203 | 0.135 | −2.464 | 0.045 to 0.092 |
| | Posterior | 0.093 | 0.189 | 0.096 | −2.277 | 0.062 to 0.136 |
| | Innovation | 0.142 | 0.197 | 0.055 | −1.643 | 0.131 to 0.159 |
| DQN | Binary | −0.070 | 0.177 | 0.247 | −3.052 | −0.187 to −0.030 |
| | Posterior | 0.133 | 0.232 | 0.100 | −2.091 | 0.089 to 0.176 |
| | Innovation | 0.154 | 0.219 | 0.064 | −1.626 | 0.137 to 0.198 |
| PPO | Binary | 0.039 | 0.126 | 0.087 | −1.591 | −0.075 to 0.145 |
| | Posterior | 0.146 | 0.213 | 0.068 | −1.377 | 0.108 to 0.173 |
| | Innovation | 0.167 | 0.227 | 0.060 | −1.230 | 0.152 to 0.176 |

**Check Q-learning by hand.** Net P&L fell by about 0.6¢. The inventory
penalty fell by about 8.0¢. The change in reward was roughly −0.6¢ + 8.0¢,
or **+7.4¢**. The penalty expresses the objective's preference for small
positions. It never debits a cash account.

### Paired gains over ordinary binary training

Each cell gives a mean difference with a 95% interval in brackets. For each
algorithm, subtract the binary-trained policy's score on the same market and
fit seed. Average the five differences within that market, then resample
the markets 2,000 times. Intervals condition on the five fits.

| Agent | Treatment | Reward change | Net P&L change |
| --- | --- | ---: | ---: |
| Q-learning | Posterior | +0.024 [0.001, 0.048] | −0.014 [−0.037, 0.009] |
| | Innovation | +0.074 [0.047, 0.103] | −0.006 [−0.033, 0.022] |
| DQN | Posterior | +0.203 [0.146, 0.262] | +0.056 [−0.001, 0.115] |
| | Innovation | +0.224 [0.165, 0.286] | +0.042 [−0.017, 0.103] |
| PPO | Posterior | +0.106 [0.085, 0.128] | +0.087 [0.066, 0.109] |
| | Innovation | +0.128 [0.108, 0.150] | +0.101 [0.081, 0.122] |

Only PPO's net P&L intervals exclude zero at this budget. DQN's mean
reward gain was the largest. It held 1.43 absolute shares at expiration
on average with innovation training, down from 3.27. A large reduction in
end-of-episode risk can improve reward even with uncertain changes in profit.

## How much training helped?

Mean reward on the same held-out markets for each independently trained
budget follows. All policies use the same default test environment.

| Algorithm | Training signal | 8,192 steps | 131,072 steps | 1,048,576 steps |
| --- | --- | ---: | ---: | ---: |
| Q-learning | Binary | 0.031 | 0.068 | 0.073 |
| | Posterior | 0.039 | 0.093 | 0.123 |
| | Innovation | 0.075 | 0.142 | 0.126 |
| DQN | Binary | −0.127 | −0.070 | −0.026 |
| | Posterior | −0.007 | 0.133 | 0.146 |
| | Innovation | 0.074 | 0.154 | 0.167 |
| PPO | Binary | −0.150 | 0.039 | −0.023 |
| | Posterior | −0.120 | 0.146 | 0.102 |
| | Innovation | 0.039 | 0.167 | 0.182 |

The innovation treatment had the highest mean reward within each algorithm
at every budget. At 8,192 steps it improved four of the five matched fits
for each algorithm. One short PPO fit still scored −0.205. A longer budget
also did little for the Q-table here. Inspect the individual fits before
deciding how much compute a new experiment needs.

## Limits and next question

These are exploratory comparisons in one simulator. The training wrapper
uses probabilities that the simulator knows by construction. No historical
book supplies those probabilities. Five seeds give limited evidence about
new training runs, and the intervals have no multiple-comparison adjustment.
The markets here differ from the first study's test set. Comparing a mean
here directly to a rule's mean in that study would mix scenario differences
with algorithm differences.

The long-budget PPO innovation result motivated a [fresh comparison with
the inventory rule](../experiments/replication-protocol.md). The protocol
uses new training seeds and new evaluation markets.

- [Design and commands](../experiments/reward-protocol.md) and [reward derivation](../docs/rewards.md)
- [8,192-step metrics](metrics/reward-8192.json), [131,072-step metrics](metrics/reward-131072.json)
  and [1,048,576-step metrics](metrics/reward-1048576.json)
- [Try two saved PPO models](../examples/policies/README.md) from training seed 11.
