# Would a public trade have filled our quote?

A printed trade tells us that someone traded. It leaves our hypothetical
queue position unknown. Try the same decisions under four execution rules
and inspect which assumptions change the resulting inventory.

## Work through one bid

From the project root, run this example after installing the base environment.
It uses two invented frames and no exchange connection.

```bash
.venv/bin/python - <<'PY'
from pmrl.agents import baseline
from pmrl.flow import Frame, Trade
from pmrl.prints import print_replay
from pmrl.spec import BookSnapshot, MarketConfig

def book(t):
    return BookSnapshot(t, "example-up", 0.48, 0.50, 3, 4)

prints = (
    Trade(1400, 1390, 0.48, 2, "SELL"),
    Trade(1600, 1590, 0.48, 2.9, "SELL"),
    Trade(1800, 1790, 0.48, 0.1, "SELL"),
)
frames = (
    Frame(1000, book(1000), (), book_received_ms=980, book_source_ms=960),
    Frame(2000, book(2000), prints, book_received_ms=1980, book_source_ms=1960),
)
config = MarketConfig(order_size=2, max_inventory=4, fee=0.005)
for rule in ("snapshot", "through", "queue", "front"):
    rows = []
    result = print_replay(
        frames, baseline("fixed"), config, session_ms=(0, 10_000),
        rule=rule, latency_ms=250, on_step=rows.append,
    )
    print(rule, result["inventory"], rows[-1]["fills"])
PY
```

The fixed policy joins the $0.48 bid for two shares at 1,000 ms, behind
three displayed shares. Its order becomes eligible strictly after 1,250 ms.
Three sellers trade a total of five shares at $0.48.

| Rule | Result | Why |
| --- | --- | --- |
| `snapshot` | No fill | The opposite best ask stayed at $0.50. |
| `through` | No fill | No trade occurred below $0.48. |
| `queue` | Buy two at $0.48 on the third print | The first 4.9 shares leave only 1.9 after the three ahead. |
| `front` | Buy two at $0.48 on the first print | We assume zero ahead. |

Both inferred purchases cost $0.96 plus $0.01 in fees. At the $0.49
midpoint, equity is $0.01. A payout of one dollar per share would leave
$1.03. A zero payout would leave −$0.97. Try replacing the last 0.1-share
print with a 0.09-share print. The queue rule no longer fills the order.

## What the replay observes

Use `pmrl.stream.read_frames(path)` on a local collector file and pass its
iterator to `print_replay`. Supply the verified market start and end as a
pair of Unix millisecond timestamps. Each run accepts one outcome token and
only decisions in the half-open session window. For each additional rule or
policy, create a fresh iterator or reuse an immutable sequence.

The [collector](../src/pmrl/stream.py) checks the market and filters raw
`last_trade_price` messages by the subscribed token before constructing
[frames](../src/pmrl/flow.py). Compact prints carry only receipt time,
exchange time, price, size and aggressor side. They contain no account
information or token identifier. A custom producer must enforce the same
filter. Never combine trades in complementary tokens or infer trades solely
from changes in displayed size.

At every frame close, the engine processes the prior orders and marks the
account. It then shows the [six observable features](contracts.md) to the
policy and posts new paper quotes. Time left uses the scheduled session
clock. Neither future prints nor any outcome enter the observation. Orders
expire after the next interval, including unfilled partial volume. The last
orders have no following observation.

A missing or stale book suppresses the decision and cancels prior orders.
A gap flag, a change in tick size or more than 1,500 ms between decisions
breaks continuity. The first usable book after a break starts fresh quotes
with the price-change feature reset. Inventory and cash remain in the ledger.
No paper order can fill across a break.

## Execution details

- **Print direction.** An aggressive SELL can buy us shares on our old bid.
  An aggressive BUY can sell our shares on the old ask. We use the price
  of our resting quote for either fill. Both sides may fill during one
  interval, at most once per side, in local receipt order.
- **Price and volume.** Under `through`, a SELL must be strictly below the
  bid or a BUY strictly above the ask. Accumulate qualifying shares on that
  side. Under `front`, add all volume at equality. Under `queue`, add only
  equal-price volume beyond the displayed size ahead at posting. An order
  deeper than the visible best has unknown depth, so `queue` excludes
  equality there. All rules require a full order's worth of eligible shares.
  Partial quantities never become positions.
- **Clocks.** Both print timestamps must strictly exceed the previous
  decision plus the delay, and both must be at or before the current
  decision. A print with a future exchange timestamp is discarded. Prints
  never move between frames. A locally received book may be visible to the
  policy when its exchange time leads receipt by at most one second. A book
  more than 2,000 ms old on either clock is stale. Hand-made frames without
  clock metadata are assumed current and counted in `unknown_book_age`.
- **Snapshot control.** This rule ignores prints for fills. It requires
  both book timestamps inside the same activation window before applying
  the [strict crossing and displayed-size checks](replay.md). A future book
  timestamp cannot establish an execution.

The optional arguments `max_gap_ms` and `max_book_age_ms` set the two age
limits for the engine. The collector has already checked recorded frames.
The [prospective comparison](../experiments/stream-protocol.md) uses five
shares per side and the same session clock across every policy and rule.

## Audit the result

| Fields | What to check |
| --- | --- |
| `frames`, `decisions`, `usable_intervals` | Frame count, accepted books, contiguous pairs after all data checks |
| `quotes`, `eligible_quotes` | Individual sides posted and sides with a usable next interval, before matching or delay tests |
| `prints`, `eligible_prints`, `dropped_prints` | Total equals accepted plus excluded. Accepted volume can be absorbed by the queue or expire underfilled. |
| `drop_reasons` | One reason per excluded print. Timing checks come first, even when a policy is idle. Valid prints in the snapshot control are ignored. |
| `source_ahead_of_receipt`, `future_source_prints`, `future_books` | Clock diagnostics. A source ahead of receipt can still precede the decision. Future means after frame close. |
| `snapshot_events` | One result per usable snapshot interval. `no_update` means the latest local book receipt was at or before the prior decision. `pre_quote_source` flags a later receipt of an older update. |
| `touches`, `through_prints`, `underfilled_sides` | Equal-price events, strict prints and incomplete sides. Touches in snapshot mode refer to the opposite book price. |
| `fills`, `buy_fills`, `sell_fills` | Filled orders. `touch_assisted_fills` require equality volume. `through_fills` includes snapshot crosses in that control. |
| `fill_quantity`, `filled_shares` | Net signed shares and gross turnover. Both sides can fill and leave net zero. |
| `inventory_before_close`, `max_abs_inventory` | Signed position before payout and peak exposure, including intermediate fills in one frame |
| `mark_to_market_pnl`, `settled_pnl`, `pnl` | Latest usable midpoint value, optional payout value and the latter when available, otherwise marked equity |

Pass `on_step=rows.append` to inspect one dictionary per frame. Its `fills`
list records the signed quantity, quote price, supporting timestamps and
basis for each fill. `cash` and `fees` are cumulative. Only pass
`settlement=0` or `settlement=1` when the subscribed token's final payout
is verified. Redemption occurs once after the last callback. A stale ending
carries forward the last accepted midpoint. A stream with no usable books
has `mark=None` and provides no trading evidence.

The ledger uses the same signed exposure and per-share fee assumptions as
the simulator. The optional risk penalty accrues on post-fill inventory per
observed interval and affects reward only. It is unsuitable as a wall-clock
risk estimate when coverage varies.

## What remains unknown

Public trade messages cannot prove complete order flow, priority, queue
cancellations, market impact or the effect of inserting this quote. Clock
skew and missing data can suppress apparent fills. The scenarios change
future positions and decisions, so they need not give ordered profit bounds.
Treat their differences as execution sensitivity. The [tests](../tests/test_prints.py)
include fractional sizes, both sides filling, gaps and the activation boundary.

See [the clock sensitivity exercise](clock-sensitivity.md) for a case in
which a few milliseconds change the apparent fill count.
