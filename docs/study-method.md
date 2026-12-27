# How to reproduce the synthetic study

The [protocol and amendment](../experiments/protocol.md) fix the budgets,
training seeds, test markets and control policy. The outcome of interest is
mean undiscounted reward relative to the inventory rule. Read mean net P&L
separately. An agent can improve its reward by carrying less inventory even
if its trading profit falls.

## Run the comparison

From the repository root, use a fresh study directory. The first two commands
install the dependencies and train 45 models. If you already have the amended
checkpoints in `runs/primary/models`, run just the last command.

```bash
uv sync --locked --extra deep
.venv/bin/python experiments/fit.py --out runs/primary --workers 2
.venv/bin/python experiments/score.py --root runs/primary --phase all
```

To score one phase, replace `all` with a phase name from the table.
The scorer publishes each complete phase under `runs/primary/scores/<phase>/`
and refuses to overwrite existing results. After an interruption, run the
remaining phases individually. The local `runs/` directory is ignored by Git.

| Phase | Scenario seeds, inclusive | Fits per algorithm | Simulator change |
| --- | --- | ---: | --- |
| `validation` | 200000–201999 | 5 at each of 3 budgets | None |
| `default` | 300000–304999 | 5 at the largest budget | None |
| `selection` | 400000–401999 | 5 at the largest budget | Informed fraction 0.80 |
| `fee` | 500000–501999 | 5 at the largest budget | $0.005 per share |
| `news` | 600000–601999 | 5 at the largest budget | Signal volatility 0.20 |

Each phase compares idle, random, fixed and inventory policies with the
specified Q-learning, DQN and PPO fits. The random control draws actions
using seed words `[314, 1, scenario_seed]`. The other policies use greedy or
fixed decisions. Validation describes how performance changes with the
training budget. All five largest-budget fits proceed to the main test
regardless of their validation results.

## Read the estimates

The scenario is the sampling unit. One scenario fixes the outcome and external
market path for all policies. Consider a toy example with two fits.

| Market | Fit A P&L | Fit B P&L | Average | Inventory P&L | Paired difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | −6 | 2 | 1 | +1 |
| 2 | 0 | 6 | 3 | 2 | +1 |

Here both paired differences are +1. The fits individually have mean P&L of
5 and 0. Those are different sources of variation. For the actual study,
average the five trained fits within each scenario, subtract inventory's
result on the same scenario and resample those differences with replacement.
The 2.5th and 97.5th percentiles of 2,000 bootstrap means give the reported
95% interval. The resampling seed is 7301.

- **`summary.json`** groups learned policies by algorithm and transition
  budget, for example `policies["dqn-1048576"]`. The control keys are
  `idle`, `random`, `fixed` and `inventory`. Read `delta_reward` and
  `delta_pnl` for the mean difference and bootstrap interval. Positive
  differences favor the named policy.
- **`fits`** contains complete summaries by training seed. **`fit_variation`**
  gives the minimum, maximum and sample standard deviation of those fits'
  mean P&L and mean reward. The bootstrap intervals condition on these
  trained models. They omit training uncertainty and multiple-comparison
  adjustments. Treat the results as descriptive.
- **`worst_5pct_mean_pnl`** averages the lowest 5% of all individual fit
  and market rows, rounding the row count up. This measures the losses
  faced when deploying one uniformly chosen fit. Averaging each market's
  P&L across fits first would hide individual losses such as −6 above.
  For the main test, 25,000 learned-policy rows represent 5,000 scenarios.
- **`episodes.csv`** contains each checkpoint stem or rule in `policy`,
  the market's `seed`, training seed and budget for fitted policies,
  outcome, net dollars, total reward, penalties, fees, fills, drawdown,
  inventory, settlement effect and counts of the seven chosen actions.
  `final_inventory` is measured just before settlement. The simulator can
  suppress a quoted side at the position limit.

For an in-memory comparison, call `experiments.score.aggregate(results, budgets)`
on the output of `pmrl.evaluation.evaluate`. Supply the four control names and
one checkpoint stem per algorithm, budget and training seed, such as
`dqn-1048576-11`. The [unit tests](../tests/test_score.py) include the toy
example and checks for mispaired scenarios.

## Check the inputs

The scorer validates checkpoint identities, training settings and the
[amended DQN action stream](algorithms.md#why-dqn-uses-a-separate-action-seed).
Keep older DQN fits in a separate directory. The `sha256` section of the
summary records digests of each checkpoint, the episode CSV, the training and
scoring scripts, protocol and dependency lock. Model paths are relative to
the study root. When scoring phases separately, the scorer checks shared
model hashes against earlier phase summaries. Reproducing a run on different
hardware can change neural training results.
