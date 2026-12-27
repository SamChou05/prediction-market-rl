# Can a learned market maker beat an inventory rule?

**The inventory rule earned the highest mean reward in the first simulator
test.** It earned $0.191 per episode, close to fixed quoting's $0.197, while
carrying about one quarter as many shares into settlement. None of the
learned policies beat it on mean reward. All active policies lost money on
average under the historical snapshot execution assumption.

These are results of a teaching experiment. Every dollar below is simulated.

## The cost of inventory

![The inventory rule kept a larger proportion of its profit after the inventory penalty than any other active policy.](reward.svg)

Reward equals net trading profit minus the sum of inventory penalties.
The penalty is a preference about risk and never debits the cash account.
The chart uses 5,000 held-out scenarios. Each algorithm was trained five
times for 1,048,576 decisions per fit and then evaluated greedily.

| Policy | Mean net P&L | Mean reward | Fills | Absolute shares at expiry | Mean P&L in worst 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inventory rule | 0.191 | 0.144 | 28.7 | 0.69 | −0.672 |
| Q-learning | 0.168 | 0.040 | 20.0 | 2.14 | −2.472 |
| Idle | 0 | 0 | 0 | 0 | 0 |
| PPO | 0.176 | −0.052 | 23.3 | 2.42 | −2.610 |
| Fixed | 0.197 | −0.053 | 36.4 | 2.71 | −2.593 |
| Random | 0.148 | −0.056 | 19.8 | 2.64 | −2.576 |
| DQN | 0.109 | −0.072 | 18.1 | 4.05 | −3.564 |

**Why this matters.** A position of four YES shares marked at 50¢ gains $2
on a YES outcome and loses $2 on a NO outcome, before any other gains or
losses. This one jump can erase dozens of small improvements in trade price.
The inventory rule quotes exclusively to reduce a nonzero position late
in the episode. Inspect the last twelve steps in the [episode explorer](../docs/commands.md)
to see the difference.

### How much confidence should we put in the difference?

Each row below uses a learner **minus** the inventory rule. First average
the five fits within each scenario, then compare policies on the same
scenario. The intervals resample the 5,000 scenario differences. They
condition on the five fitted policies, with no adjustment for multiple tests.

| Learner | Reward difference | Paired 95% interval | Net P&L difference | Paired 95% interval | Range of mean rewards across fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q-learning | −0.104 | [−0.130, −0.077] | −0.024 | [−0.050, 0.002] | −0.002 to 0.071 |
| DQN | −0.216 | [−0.260, −0.173] | −0.083 | [−0.126, −0.039] | −0.120 to −0.014 |
| PPO | −0.196 | [−0.224, −0.168] | −0.015 | [−0.043, 0.012] | −0.397 to 0.098 |

The reward intervals all fall below zero. The P&L intervals for Q-learning
and PPO include zero. PPO also varied widely by training seed. Looking at
just the seed 11 example would hide that variability. A model's mean reward
can improve while its lower tail remains worse than the benchmark's.

## Does training longer help?

Validation uses a separate set of 2,000 scenarios. Entries are mean reward
across five fresh fits per budget. We fixed the largest budget for the
main test before seeing these results.

| Algorithm | 8,192 steps | 131,072 steps | 1,048,576 steps |
| --- | ---: | ---: | ---: |
| Q-learning | −0.021 | 0.000 | 0.003 |
| DQN | −0.168 | −0.112 | −0.004 |
| PPO | −0.196 | 0.041 | −0.066 |

PPO performed better at the middle budget on validation. These are distinct
training runs, so the table cannot establish when one particular run peaked.
The inventory rule's validation mean was 0.155.

## Stress tests

Each column shows mean reward on 2,000 new scenarios with one changed
parameter. We use the same frozen policies for each test. Scenarios are
paired across policies within a column. Different columns use different
seeds, so their absolute differences include simulation noise.

| Policy | Informed fraction 80% | Fee $0.005 per share | Signal volatility 0.20 |
| --- | ---: | ---: | ---: |
| Idle | 0 | 0 | 0 |
| Inventory rule | −0.086 | 0.011 | 0.021 |
| Fixed | −0.321 | −0.236 | −0.183 |
| Random | −0.172 | −0.160 | −0.147 |
| Q-learning | −0.114 | −0.060 | −0.065 |
| DQN | −0.102 | −0.190 | −0.121 |
| PPO | −0.255 | −0.159 | −0.111 |

When takers had advance information more often, idle had the highest mean
reward. DQN still earned $0.077 in mean net P&L in that condition. Its
inventory penalty more than offset it. The exercise distinguishes a policy's
cash outcome from the objective used to judge it.

## Historical order books

The [five-minute archive](../docs/archive.md) supplied 44,953 usable
one-second intervals across 320 markets. Another 151 markets had no valid
consecutive pair and were excluded. We kept all eligible markets, including
those without fills. One portfolio spans the segments of each market and
settles once. The 320 observations cover only 257 time windows, so do not
treat them as independent.

In this scenario a buy fills only if the next ask falls strictly below the
old bid, with sufficient depth. A sale requires the reverse. The execution
price is the old quote. A qualifying move therefore starts the new position
at a loss relative to the observed midpoint. An unchanged price with heavy
trading earns no fills. This rule favors adverse moves and cannot identify
real execution probabilities.

| Policy | Settled P&L | Last midpoint P&L | Settled with $0.005 fee | Fills | No fills | Absolute shares at expiry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 0 | 0 | 0 | 0 | 100% | 0 |
| Fixed | −0.761 | −0.706 | −0.845 | 16.70 | 14.7% | 2.16 |
| Inventory rule | −0.667 | −0.636 | −0.738 | 14.26 | 14.7% | 1.08 |
| Q-learning | −0.504 | −0.477 | −0.558 | 10.885 | 18.0% | 1.625 |
| DQN | −0.472 | −0.457 | −0.519 | 9.45 | 21.9% | 1.38 |
| PPO | −0.599 | −0.572 | −0.661 | 12.46 | 16.6% | 1.86 |

DQN lost the least among active policies and traded least often. Its
relative performance could arise from lower exposure to the fill rule.
Restricting attention to the 193 markets with at least 150 observed seconds
left every active policy negative. At a simulated delay of 1,000 ms, every
policy had zero fills by construction. The archive has no exchange update
times and the next receipt time falls exactly on the activation boundary.
The [trade-data investigation](../docs/execution-data.md) explains why
historical trade prints cannot resolve this ambiguity at one-second precision.

The simulation and archive use one-share orders, a five-share limit, signed
positions, no market impact and no explicit collateral budget. These are
research assumptions. We make no claim that a venue would accept these
orders or that the returns are achievable.

## Follow-up

[What changes when the learner sees a less noisy reward?](rewards.md)
We repeated training with two different ways to reduce payout noise,
then tested on new markets with actual binary settlement.

[Two football markets](field.md) show how to handle an interrupted
recording and reconcile an open position with a later verified payout.

[Eight scheduled Bitcoin sessions](stream.md) compare price crosses with
actual public trade prints. Four met the observation threshold. The report
keeps the original and exploratory clock assumptions separate.

## Audit trail

- [Synthetic design](../experiments/protocol.md) and [reproduction commands](../docs/study-method.md).
  The test always uses binary settlement. The initial DQN fits with coupled
  exploration streams were replaced before scoring.
- [Validation](metrics/validation.json), [main test](metrics/default.json),
  [informed flow](metrics/selection.json), [fees](metrics/fee.json) and
  [volatility](metrics/news.json) include per-fit metrics, model hashes,
  bootstrap settings, seeds and raw CSV hashes.
- [Historical design](../experiments/archive-protocol.md) and [archive metrics](metrics/archive.json)
  include per-asset slices and data-quality counts. Data adapted locally
  from [PolyOrderbooks v1.0.1](https://doi.org/10.5281/zenodo.22084977),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The historical
  run used the lockfile at commit `2785fde`. The next lock revision added
  an optional WebSocket reader. No training or evaluation dependency changed.
- [Rebuild the figure](../experiments/figure.py) with the checked-in data
  using `python experiments/figure.py`. The [three example models](../examples/policies/README.md)
  use the first training seed from the main study.
