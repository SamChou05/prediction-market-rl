# What if we trained again?

One policy earns 18¢ per simulated episode and another earns 14¢. How certain
are we that training again will give the same advantage? Two sources of
uncertainty matter. **Test scenarios** determine which price paths and
resolutions we encounter. **Training seeds** determine which policies we
learn. A narrow interval over markets can coexist with unstable training.

The [replication design](../experiments/replication-protocol.md) pairs twelve
ordinary PPO fits with twelve trained using the
[innovation adjustment](rewards.md). Each faces exactly the same test paths
as the inventory rule. We keep the fits separate when computing tail losses.

## A tiny example

Suppose the difference in reward between a learner and a rule in cents is

| Fit | Market A | Market B | Market C | Mean |
| --- | ---: | ---: | ---: | ---: |
| First | 4 | 6 | 8 | 6 |
| Second | −6 | −4 | −2 | −4 |
| Mean | −1 | 1 | 3 | 1 |

Both fits do better in market C. The first fit always wins. The second always
loses. The average advantage is 1¢. Treating these six cells as independent
experiments would ignore both patterns.

A bootstrap constructs new tables by sampling with replacement.

1. Draw three market labels, say A, A and C. Keep both fits. The new mean
   is (−1 − 1 + 3) / 3, about **0.33¢**. This asks how the same policies
   might behave on other draws of test markets.
2. Keep that market draw. Independently draw two fit labels, say second and
   second. Take every combination of the drawn labels. Each row is now
   −6, −6 and −2, so the mean is **−4.67¢**. This also varies the training
   sample. A single fit draw applies to the entire table.
3. Repeat and take the central 95% of each collection of means. These are
   approximate uncertainty intervals for the average difference. They say
   little about the range of losses on an individual market.

The [implementation](../experiments/replicate_stats.py) counts how often
each label was drawn. This produces the same means without copying the
entire table 2,000 times. [Tests](../tests/test_replicate_stats.py) check the
calculation against explicitly rebuilt small tables.

## Reproduction

Run from the project root with CPU neural training installed. These are
longer experiments. For a first lesson, start with the
[saved models](../examples/policies/README.md) instead.

```bash
uv sync --locked --extra deep
.venv/bin/python experiments/replicate_fit.py --root runs/replication
.venv/bin/python experiments/replicate_score.py --root runs/replication
```

The trainer reuses compatible finished fits if interrupted. The scoring
script requires every fit before starting. It verifies checkpoint and
experiment fingerprints across phases and refuses to replace completed
results. To rerun only an unfinished phase, supply `--phase` and one of
`default`, `selection`, `fee`, `news` or `combined`.

Each phase saves `episodes.csv` and `summary.json` under
`runs/replication/scores/<phase>/`. The default file also contains a
`matched_subset` restricted to the 2,500 markets used for the stress tests.
Compare the fee shock with this subset. How close is the drop in profit to
0.005 times the mean number of filled shares? Explain why this identity
need not work when volatility changes too.

[See the completed results and uncertainty intervals](../results/replication.md).
