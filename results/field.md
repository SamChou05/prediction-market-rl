# How much is a paper position worth when the feed stops?

A fixed quoting policy showed **+$0.375** on the last usable Hearts book.
It was short three YES shares. Holding those shares until the verified YES
payout would have left **−$1.11** in the simulated account. This example
illustrates why the final available midpoint and payout need separate columns.

We recorded the public YES books of two football markets on December 27,
2026. All timestamps below are UTC. The recordings contained **7,651 usable
two-sided snapshots before filtering for age**. We applied the policies
offline to the recorded observations. No orders were placed.

## Coverage comes first

| Market | First book | Last book | Polls | Valid books | Internal gaps | Median interval | 95th percentile age |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chelsea FC | 08:42:30 | 15:18:33 | 4,579 | 4,562 | 12 | 5.191 s | 8.53 s |
| Heart of Midlothian FC | 08:42:31 | 13:12:21 | 3,122 | 3,089 | 27 | 5.191 s | 27.53 s |

We requested a book every five seconds plus network time, capped at 7,200
attempts or 18:12 UTC. **Both recordings stopped early.** Chelsea lost a
usable two-sided book for five consecutive polls. Hearts had five consecutive
exchange timestamp validation failures. We retained each valid prefix and
made no attempt to join across an outage. The log identifies invalid
timestamps, but lacks the rejected values needed to quantify the offset.
The last observed midpoint was 98.5¢ for Chelsea and 50.5¢ for Hearts.

These recordings started before the recorder began storing explicit gap
flags. An eight-second cutoff reproduced every internal break identified
by the poll logs. No terminal outage can appear between two rows. This is
why the replay can report a valid final mark even when a collection failed.
On Hearts the best bid or ask changed across 15 of 27 interrupted pairs,
versus 165 of 3,061 uninterrupted pairs. Gaps span longer periods and may
also coincide with increased activity. Ignoring them could distort the
apparent trading opportunities.

## One policy decision at a time

Use the [fixed and inventory rules](../docs/algorithms.md#controls) and the
[seed 11 Q-table](../examples/policies/q.json) trained for 1,048,576 simulator
decisions. Post one-share orders, cap absolute inventory at five and charge
no fee. A fill requires the next opposite price to move **strictly through**
a prior quote with sufficient depth. Both test markets use hypothetical
signed positions with no funding or collateral model.

The [field method](../docs/field-method.md) counts 7,200 planned observation
slots. Missing polls do not advance the policy clock. The agent trained
on 60-step episodes. Neither replay approaches zero remaining time, so the
policy receives no signal to wind down before the recording stops. The
market end time was not used as a proxy for the final payout.

The table uses a five-second age limit and 250 ms delay. Dollar values
apply to **one recorded market** each. Positions are signed YES shares.
The final column assumes all outstanding quotes expire at interruption,
with no further trades and all remaining shares held to resolution.

| Market | Policy | Inferred fills | Shares | Last midpoint P&L | If NO | If held to YES payout |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chelsea | Fixed | 12 | −2 | −0.450 | +1.52 | −0.48 |
| Chelsea | Inventory | 12 | −2 | −0.430 | +1.54 | −0.46 |
| Chelsea | Q-table | 11 | −1 | −0.045 | +0.94 | −0.06 |
| Hearts | Fixed | 21 | −3 | +0.375 | +1.89 | −1.11 |
| Hearts | Inventory | 17 | −1 | +0.205 | +0.71 | −0.29 |
| Hearts | Q-table | 4 | 0 | +0.020 | +0.02 | +0.02 |

For the fixed Hearts account, cash was $1.89. At a 50.5¢ mark,
`1.89 − 3 × 0.505 = 0.375`. At payout, `1.89 − 3 × 1 = −1.11`.
The missing final part of the book means we cannot say how an actively
quoting policy would have finished. Two interrupted markets cannot establish
a policy ranking.

## Why changing latency barely helped us learn

Consider two consecutive observations. Both must pass the age check, and
the next exchange update must be strictly later than the earlier receipt
plus the delay. These counts precede any policy or depth tests.

| Market | Age limit | Fresh rows | Timely pairs at 0 ms | At 250 ms | At 1,000 ms | Strict price crosses at each delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chelsea | 5 s | 3,997 | 3,584 | 3,577 | 3,460 | 12 |
| Chelsea | 60 s | 4,562 | 4,008 | 3,977 | 3,840 | 12 |
| Hearts | 5 s | 2,068 | 1,627 | 1,621 | 1,564 | 21 |
| Hearts | 60 s | 3,070 | 2,054 | 2,029 | 1,945 | 21 |

The eligible pairs changed, but all price crosses in those pairs passed
even the longest delay. All six settings produced identical fill counts,
positions and P&L for each policy on each tape. Five-second sampling tells
us little about what happened within a second.

## Audit trail

The [metrics and resolution records](metrics/field.json) include every
rejected poll index, tape and model fingerprints, the timing grid, and the
fields used to verify both YES payouts. Raw recordings stay local.
Both public views had to agree on the closed market, slug, condition,
token identities, outcome names, binary prices and unique winner.
We read the final labels after both recordings stopped.

- Chelsea FC — [market record](https://gamma-api.polymarket.com/markets/7923692) and
  [outcome tokens](https://clob.polymarket.com/markets/0x02eaa661e201325f7dd47d3314a43709ab000300000000000000000000000200).
- Hearts — [market record](https://gamma-api.polymarket.com/markets/8008434) and
  [outcome tokens](https://clob.polymarket.com/markets/0x0287633c694898dfec4e384ec3584836b2000300000000000000000000000000).

To rerun on a retained file, substitute the corresponding path.

```bash
.venv/bin/python experiments/field.py runs/field/hearts.jsonl --steps 7200 --max-gap-ms 8000 --model examples/policies/q.json
.venv/bin/python experiments/field_coverage.py runs/field/hearts.jsonl
```

To practice without the local raw tapes, use the
[small synthetic example](../docs/field-method.md#run-a-comparison).
