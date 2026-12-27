# Would an observed trade have filled our order?

**Changing one execution assumption nearly doubled the fixed policy's
fill count.** In the four eligible five-minute Bitcoin markets, requiring
a trade through our price produced 27.25 simulated fills per market on
average. Giving our orders first priority at the same price produced 52.
The assumed delay was 250 milliseconds. We never entered a queue or placed
an order, so the true number of fills remains unknown.

## What was recorded

The [prospective plan](../experiments/stream-protocol.md) specified eight
hourly attempts on December 27, 2026, before the first session. Each observed
the Up token for five minutes starting on the hour. We recorded the public
book and anonymous trades on a local one-second decision clock.

All eight captures completed, with 2,384 frames and 12,099 trade prints.
Only four reached the planned minimum of 240 valid two-sided observations.
The others stay in the coverage table. All eight payouts were checked
against the public market and outcome-token records. The score report
counts only the four eligible payouts.

| UTC | Valid books | Trades | First → last usable midpoint | Seconds left at last mark | Up payout | Included |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 10:00 | 261 | 1,450 | 0.525 → 0.9985 | 37.2 | 1 | Yes |
| 11:00 | 217 | 1,068 | 0.465 → 0.9985 | 72.3 | 1 | No |
| 12:00 | 221 | 750 | 0.475 → 0.0015 | 65.2 | 0 | No |
| 13:00 | 295 | 1,961 | 0.615 → 0.9955 | 3.3 | 1 | Yes |
| 14:00 | 212 | 1,472 | 0.495 → 0.9985 | 73.3 | 1 | No |
| 15:00 | 259 | 797 | 0.545 → 0.0015 | 38.3 | 0 | Yes |
| 16:00 | 215 | 1,912 | 0.465 → 0.9985 | 74.3 | 1 | No |
| 17:00 | 265 | 2,689 | 0.455 → 0.9850 | 25.2 | 1 | Yes |

An incomplete book near expiry can remove a substantial part of the
session. This coverage filter can favor markets that stay two-sided for
longer. A lost interval cancels previous quotes. Cash and inventory carry
forward. No policy ever sees the future payout.

## Four execution assumptions

Each eligible market gets equal weight. Orders are **five shares** with
a 25-share cap and zero fee. All methods require enough supporting volume.
The snapshot case checks the next displayed opposite price. Trade cases
use public prints. See the [worked queue example](../docs/prints.md).

- **Snapshot** requires the opposite best price to move strictly through our quote.
- **Through** requires aggressive trades strictly through our quote.
- **Queue** also credits trades at the quote after displayed volume ahead of us.
- **Front** allows trades at the quote with no assumed volume ahead.

The learned policies are the original seed 11 Q, DQN and PPO examples,
trained with binary rewards. The later innovation experiment is separate.
These are five-share paper results. Direct dollar comparisons with the
one-share archive or training study would be misleading.

### Mean settled P&L in simulated dollars at 250 ms

| Policy | Snapshot | Through | Queue | Front |
| --- | ---: | ---: | ---: | ---: |
| Fixed | −7.506 | −8.691 | −8.393 | −7.285 |
| Inventory | −7.846 | −4.030 | −3.731 | −3.325 |
| Q-learning | −4.274 | −7.886 | −7.886 | −9.564 |
| DQN | −3.690 | −4.834 | −4.671 | −5.994 |
| PPO | −5.637 | −8.891 | −8.880 | −10.199 |

### Mean order fills and absolute shares at settlement

Read each cell as **filled orders / absolute final shares**. Final shares
are measured before payout.

| Policy | Snapshot | Through | Queue | Front |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 41.25 / 16.25 | 27.25 / 23.75 | 28.25 / 23.75 | 52.00 / 22.50 |
| Inventory | 33.75 / 8.75 | 24.25 / 8.75 | 25.25 / 8.75 | 48.75 / 6.25 |
| Q-learning | 20.00 / 7.50 | 18.25 / 23.75 | 18.25 / 23.75 | 32.50 / 25.00 |
| DQN | 24.75 / 11.25 | 22.00 / 15.00 | 22.75 / 13.75 | 39.75 / 16.25 |
| PPO | 34.50 / 7.50 | 25.50 / 17.50 | 26.50 / 17.50 | 43.25 / 11.25 |

For the fixed policy under **Through**, the four signed ending positions
were −25, −20, −25 and −25 shares. The 15:00 market paid zero and the short
made $8.60. The three Up wins left losses of $11.44, $14.425 and $17.50.
The policy's mean P&L at the last available midpoint was −$8.575 per market.
After the payout it was −$8.691. One changed outcome or missed sequence of
fills could matter a great deal with only four markets.

## Which evidence passed the clocks?

Both source and receipt times had to be later than quote activation and
no later than the next decision. There were 1,072 contiguous intervals
containing 6,700 prints. Only 540 of the final book updates passed this
clock screen at 250 ms. Of the prints, 4,952 passed. These are counts of
evidence before price, size and quote selection.

Of the 4,952 timely Up prints, 4,190 (84.6%) were labeled BUY, representing
87.15% of their share volume. The replay treats these as potential takers
of our sell quotes. The imbalance helps explain the fixed policy's short
positions. This describes a single token feed during four brief sessions.

| Fixed policy | Fills at 0 ms | Fills at 250 ms | Fills at 500 ms | Marked P&L at 250 ms | Settled P&L at 250 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Snapshot | 41.25 | 41.25 | 41.25 | −7.394 | −7.506 |
| Through | 34.75 | 27.25 | 19.75 | −8.575 | −8.691 |
| Queue | 35.75 | 28.25 | 20.25 | −8.276 | −8.393 |
| Front | 70.00 | 52.00 | 37.25 | −7.188 | −7.285 |

A book only records its latest update. At 10:00 and 13:00, source clocks
often ran ahead of local decision time. The primary clock filter admitted
only 12 and 8 book intervals, respectively. At 15:00 and 17:00, every
contiguous book interval passed. Those last two sessions accounted for
160 of the fixed policy’s 165 snapshot fills. The same intervals passed at
all three delays. Treating the identical snapshot counts as evidence of low latency
risk would be a mistake.

### Separate exploratory clock check

After inspecting the first recording we specified a
[second timing rule](../docs/clock-sensitivity.md). Cap each already
received source timestamp at its local receipt time, without moving it to
a different frame. This changes which late source stamps qualify. It does
not estimate the offset between the clocks.

At 250 ms, all 1,072 contiguous book updates and 4,987 prints now passed.
Fixed snapshot fills rose from **41.25 to 84.50**, and mean settled P&L
fell from **−$7.506 to −$15.046**. The mean fixed trade-through count
remained 27.25, while its mean settled P&L changed from −$8.691 to −$9.090.
The same count can conceal fills at different times and prices.

## What to take away

All 60 combinations of policy, delay and fill assumption had negative
mean settled P&L on the eligible markets. Those comparisons reuse the
same four events. Inserting an actual order could change the book, the
queue and subsequent trades. These results illustrate sensitivity to a
model of execution. They cannot establish real expected returns.

- [All attempts and 60 group summaries](metrics/stream/summary.json)
- [Resolution evidence](metrics/stream/resolutions.json) includes the relevant
  fields fetched again at 17:19 UTC. [Offline checks](../tests/test_public_evidence.py)
  reproduce the original eight label files' fingerprints and verify the payout accounting.
- [Market-level results](metrics/stream/sessions.csv) with signed position,
  final midpoint, settled P&L, fills and timing diagnostics for each case
- [Exploratory timing results](metrics/stream/clock-sensitivity.json)
- [Collect a new public session](../docs/stream.md) or [replay the synthetic example](../docs/prints.md).
  Compact raw recordings stay local. Exact replays require those recordings,
  whose fingerprints appear in the primary summary.
