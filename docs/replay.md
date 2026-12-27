# Replay and paper trading

The same policy can quote a synthetic market, a saved sequence of best bids and
asks, or a live stream of public books. In replay and paper mode the policy
only updates an in-memory account. The replay engine has no exchange client.

## Try a round trip

From the repository root after `uv sync --locked`, run the fixed policy on
the [twelve synthetic snapshots](../data/examples/synthetic.jsonl).

```bash
uv run --locked python - <<'PY'
from pathlib import Path
from pmrl.agents import baseline
from pmrl.replay import read_books, replay
from pmrl.spec import MarketConfig

def show(row):
    print(row["status"], row["fill_quantity"], row["fill_price"],
          row["inventory"], round(row["pnl"], 4))

summary = replay(
    read_books(Path("data/examples/synthetic.jsonl")),
    baseline("fixed"),
    MarketConfig(),
    on_step=show,
)
print(summary)
PY
```

The fixed policy joins both displayed prices. Each row first resolves the
**previous** orders, then posts new quotes for the next interval.

| Row | Best bid / ask | Inferred fill | Inventory | Cash | Equity |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | 0.48 / 0.50 | None on arrival | 0 | 0.00 | 0.00 |
| 2 | 0.46 / 0.48 | Touch only at 0.48 | 0 | 0.00 | 0.00 |
| 3 | 0.43 / 0.45 | Buy at the prior bid of 0.46 | 1 | −0.46 | −0.02 |
| 4 | 0.46 / 0.48 | Sell at the prior ask of 0.45 | 0 | −0.01 | −0.01 |

Why does the round trip lose a cent? The book moved down through our bid,
and we repriced our ask at 0.45 in the new market. A passive strategy can
lose money even with zero fees.

After all 12 rows you should see five fills, one share left, cash of −0.44
and a last mark of 0.39. Marked profit is −0.05. The inventory penalty totals
0.0015, so the cumulative reward is −0.0515. All amounts are synthetic
dollars. Floating-point display can differ in the last decimal places.

**Experiment.** Try `latency_ms=4900`. A source update in this example comes
4,900 ms after the prior decision. Our strict timing rule now excludes every
otherwise eligible cross. Check `latency_crosses` and `fills`. Try the
inventory policy next. How does the number of shares held at the end change?

## Input contract

Pass a chronological iterable of [BookSnapshot](../src/pmrl/spec.py) objects or
use `read_books(path)` for UTF-8 JSON Lines. The file parser reports the path
and line number for malformed rows. The following is one complete row.

```json
{"timestamp_ms":1700000000000,"token_id":"synthetic-yes","bid":0.48,"ask":0.50,"bid_size":23,"ask_size":31,"tick_size":0.01,"source_ms":1699999999900}
```

- Use one token per run. The local receipt time `timestamp_ms` must increase
  strictly, in Unix milliseconds. Never sort a tape by later exchange updates.
- Prices are dollars per share. Both sides must be present, strictly inside
  (0, 1), uncrossed and on the price grid. Sizes are positive shares at the
  best prices. The default tick is 0.01. A changed grid expires old orders.
- Supply `source_ms` when you know the last exchange update time. It cannot
  exceed receipt time. Synchronize both clocks for latency studies. If
  omitted, receipt time substitutes for update time and age cannot be checked.
- Exclude outcomes, future trades and later summaries from the input. The
  [data notes](data-research.md) describe acquisition and archive limitations.

## Fill model and clock

A top-of-book snapshot does not reveal queue priority, cancellations or the
full sequence of trades. The following assumptions define a hypothetical
fill scenario. They can miss real trades and infer trades that never occurred.

1. Quotes use the shared [market rules](../src/pmrl/market.py) for tick
   rounding, one-sided orders, order size and the inventory cap. A quote is
   active for at most one observation interval. The final quotes expire unused.
2. The next best ask must be **strictly below** our old bid for a buy. The next
   best bid must be **strictly above** our old ask for a sale. A touch gives
   no fill. The opposite best level must show enough size for the entire order.
   We use the old limit price and allow at most one fill per row.
3. The crossing update must be later than the prior receipt time plus
   `latency_ms` (default 0). A move on or before the decision time counts as
   a pre-quote cross. A later move within the delay counts as a latency cross.
   This filter cannot reconstruct the book at the moment of activation.
4. A receipt gap over `max_gap_ms` (default 60,000) cancels old quotes.
   Choose the threshold from the sampling interval and monitor skipped
   polls. Missing observations inside the threshold remain invisible.
5. A source older than `max_age_ms` (default 60,000) at receipt, or a source
   time that moved backward, cancels quotes and skips the decision. Keep the
   last accepted mark. On recovery, as after a gap or tick change, set the
   one-step price-change feature to zero. Revalue held inventory at the new
   mark, including the change through the interruption.
6. After fills, mark equity to the current midpoint, subtract inventory risk
   from the reward and call the policy. The six [features](contracts.md)
   use the same units as the simulator. At zero-based row index `i`, the time
   feature is `max(0, 1 - i / config.steps)`. Set this horizon **before**
   starting. The engine continues after the horizon. This feature describes
   a session clock and carries no guarantee of the event resolution time.

Charges are `config.fee` per filled share. The inventory penalty is
`config.risk_penalty * inventory**2` once per interval, including stale rows
while holding inventory. There is no interval before row one. Keep sample
cadence fixed when comparing rewards. The penalty is per observation and
ignores the elapsed duration of a gap. A short position represents signed
YES exposure in the simplified ledger. Actual collateral, order minimums,
market-specific costs, market impact and maker incentives are outside the model.

## Streaming and finalization

`replay(snapshots, policy, config, on_step=...)` consumes a generator one row
at a time. For explicit lifecycle control, construct
`ReplayEngine(policy, config, latency_ms=100)`, call `engine.observe(book)` on
each arrival, then call `engine.finish()` once. Recreate a stateful policy
with the same seed for each comparison.

By default, open inventory is marked at the last usable midpoint. This mark
can differ from the price available for liquidation. If a verified final
payout is available, use `settlement=1` for YES or `settlement=0` for NO
when finishing. Settlement closes the account's inventory after the last
decision. Keep the payout hidden from the policy.

Each callback receives a dictionary with receipt and source times, observed
prices, the previous order's `status`, signed `fill_quantity` and `fill_price`,
the current `mark`, cumulative cash, inventory, fees and P&L, the interval
reward, and the new `action`, `quote_bid`, `quote_ask`. Missing quotes are
`None`. Summing interval rewards excludes the optional payout adjustment.
Add `pnl - mark_to_market_pnl` from the final summary to reconcile them.

| Summary fields | Interpretation |
| --- | --- |
| `status` | `ok` if the final book is usable, `stale_end` if the mark is carried forward, `all_stale` if no book is usable |
| `snapshots`, `decisions`, `quotes` | Rows received, policies evaluated, individual quoted sides including unused final quotes |
| `fills`, `buy_fills`, `sell_fills`, `filled_shares` | Inferred orders and absolute volume |
| `gaps`, `stale`, `tick_changes`, `unknown_source` | Data quality and grid diagnostics |
| `touches`, `insufficient_size`, `pre_quote_crosses`, `latency_crosses` | Potential fills excluded by the model |
| `last_timestamp_ms`, `mark_timestamp_ms`, `mark` | Final receipt time and the most recent usable midpoint's receipt time and price |
| `max_abs_inventory`, `inventory_before_close`, `inventory` | Peak exposure, signed exposure before payout and remaining position |
| `cash`, `fees`, `mark_to_market_pnl`, `settlement`, `pnl` | Cash after fees and any payout, cumulative fees, marked value, optional outcome and final equity |
| `risk_cost`, `reward` | Cumulative penalty and final equity less that penalty |

An all-stale stream generates no decisions. Its zero P&L provides no evidence
about strategy quality. For historical comparisons, run each policy on the
same held-out tapes and report the number of usable observations alongside
profits and inventory risk.

### Choose the horizon before running

A session uses the configured number of steps. After that many snapshots
the time-left feature stays at zero. Check `decisions_past_horizon` in the
summary. For a five-minute market sampled each second, use 300 steps, even
when some observations are missing. Time here counts samples. It does not
reconstruct a wall-clock expiry. The [BTC example](history.md) supplies a
configuration for that session.

`gap_before` is set after a skipped public request or unusable book. The next
good row starts fresh and cannot fill the earlier quote. For a tape collected
every five seconds, `--max-gap-ms 8000` provides a second safeguard against
unobserved intervals. Account for network delays when setting the threshold.

When event times are known in advance, pass `session_ms=(start, end)` to
`ReplayEngine` or `replay`. Both arguments are UTC Unix milliseconds. The
engine uses `(end - timestamp_ms) / (end - start)` for the time feature
and requires each observation to be within the half-open session. This
preserves elapsed time through missing observations. One engine can retain
the portfolio across all valid segments of one contract. Mark a break with
`gap_before=True` on the first snapshot of each subsequent segment.
