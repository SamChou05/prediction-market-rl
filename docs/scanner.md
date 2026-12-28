# Automated mispricing scanner

**Question** — Does an independent forecast beat the prices at which a paper
buyer could enter, after visible depth, taker fees and an extra execution cost?

The first experiment follows BTC, ETH, SOL and XRP five-minute Up or Down
markets on Polymarket. These frequent settlements let you check a hypothesis
quickly. The model is a simple statistical benchmark. The project's market
making agents do not generate the forecasts.

## Start, inspect and pause

On macOS, double-click **Run Paper Scanner.command**. From any supported
platform with [uv](https://docs.astral.sh/uv/), run from the project root

```bash
uv run --locked pmrl desk --scan --open
```

The default page is [the local scanner](http://127.0.0.1:8765/scanner).
If Market Desk is already running, click **Scanner**, then **Start scanner**.
You can also specify `--port 0` for a free port when launching a separate
experiment. Use one server per journal.

- **Scans** shows the most recent 24 decisions. Click a symbol to inspect
  the inputs, chosen side, fee, delay and two quotes. A skip is a result.
  The scanner does not retry that market to find a more attractive fill.
- **Paper trades** shows the most recent 30 buys. Net realized profit and
  loss (P&L) excludes unresolved positions. Cash available deducts their
  full entry costs. The cumulative chart appears after at least two
  different five-minute windows with settled trades. It groups results by
  market start, so an older result may appear later.
- **Pause scanner** stops new entries and outcome checks. Resume to catch
  up on pending outcomes. Missed entry windows stay missed. The server
  remembers your last switch setting. Starting with `--scan` turns it on.
- Closing the browser leaves the local worker running. The Mac must be
  awake, online and running the process to collect data. Closing its
  terminal, stopping the process or restarting the computer can interrupt
  collection. Reopen the launcher to continue. The project does not install
  a login service or change power settings.

## The signal

Each window normally gets one evaluation at second 120. A late startup
can evaluate before second 210. All four assets use the same rule. The
scanner validates symbol, time interval, outcome order, token identities,
contract rules and fee schedule against two public Polymarket endpoints.
Missing data, unsupported contracts and conflicting records cause a skip.

Polymarket specifies the starting and ending Chainlink time-weighted average
prices (TWAPs) for these contracts. The scanner only accepts the observed
60-second rule with equality awarded to Up.
[Polymarket resolution](https://docs.polymarket.com/concepts/resolution)

The proxy uses public Coinbase USD data.

1. Read 61 contiguous one-minute [candles](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles)
   that finished before or at the event start. The opening proxy averages
   the preceding minute's open, high, low and close.
2. Estimate one-minute volatility from the sample standard deviation of
   60 close-to-close log returns. Use a floor of 0.0002. Read the latest
   [trade](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-ticker).
   Reject an old or future trade and invalid market data.
3. Let `R` be seconds from the trade timestamp to the end, `S` the trade
   price, `A` the opening proxy and `σ` the one-minute volatility. Calculate

```text
sd    = sqrt(σ² × (R − 40) / 60 + 0.0002²)
P(Up) = NormalCDF(log(S / A) / sd)
```

The approximation assumes driftless Gaussian log returns. Under a Brownian
model, averaging the final minute contributes roughly 20 seconds of variance
in addition to the lead time before that minute. The floor and the separate
2 basis points of proxy noise are assumptions. Coinbase and Chainlink can
diverge, especially during fast moves. The proxy may be very overconfident.
Test its accuracy against the market midpoint on the same selected entries.

## How a paper buy qualifies

A new account has $1,000 of fictitious cash. Each entry requests 10 shares,
with an aggregate maximum of $100 committed to unresolved positions.

- Walk both outcomes' asks, cheapest first, for the full size. Require the
  venue minimums, at least $1 gross cost, a two-sided book, spread at most
  5¢ and enough shares. Use the larger market and book size minimum.
- Estimate fees by summing `size × rate × price × (1 − price)` over the
  consumed levels. Verify each rate using [CLOB market details](https://docs.polymarket.com/api-reference/markets/get-clob-market-info).
  Charge a further 0.5¢ per share as an execution allowance.
  [Fee calculation](https://docs.polymarket.com/trading/fees)
- Rank eligible sides by the model probability minus the all-in cost per
  share. Require at least 3¢ per share. Freeze the probability and the side.
  Wait one second and request a fresh book. The displayed fill and the
  hurdle must still hold. Use the second price walk for the paper account.
- Require both initial book timestamps within two seconds of one another,
  books no more than five seconds old and a reference trade no more than
  ten seconds old at both checks. Allow book timestamps up to 500 ms ahead
  of receipt. A confirmation needs a source timestamp after the decision.
- Paper fills assume the second book could be taken in full within the
  cost limit. Cancellations, race conditions, venue rounding, latency,
  rebates and exact matching behavior can change a real fill. There is
  no order submission, account access, wallet or signing path.
- Hold through resolution. Start checking 30 seconds after the market
  ends, then retry pending entries at most once per minute, up to 12 per
  cycle. Both Gamma and CLOB must confirm the same binary payout and
  token. Ambiguous records stay open and use paper capital.

## How to decide whether there is an edge

Read the [fixed protocol](../experiments/scanner-protocol.md) before interpreting the
results. The first review covers 168 hours from the earliest recorded
market start, for up to 8,064 decisions. The scanner continues afterwards.
Keep the original cohort separate when judging this version.

- **Net P&L** equals verified payout minus delayed entry cost, fees and the
  allowance. The primary statistic is mean net dollars per settled trade
  versus zero for sitting out. Return on cost divides total settled net
  P&L by the sum of settled entry costs. It is not a return on the initial
  cash balance.
- **Uncertainty** uses a 95% percentile interval for the mean, resampling
  complete UTC hours grouped by market start. It uses 2,000 draws with
  seed 7301 after at least 20 distinct hours with settled entries. This
  preserves within-hour dependence. Correlation across hours, repeated
  checks, selection and missing outcomes still limit inference.
- **Brier score** averages squared probability errors. Lower is better.
  Beating the midpoint on this measure can coexist with negative net P&L.
  Check the unresolved costs, data gaps and the difference between gross
  and net results before drawing conclusions.

## Audit and storage

Use **Export CSV** to download every recorded observation, including skips.
The `start` field is UTC Unix seconds. Fields ending in `_ms` use milliseconds.
Prices are dollars per share, probabilities and rates are fractions, and
costs, allowances, fees and profits are total dollars. The `result` field
is 1 or 0 for the chosen side and blank for an unresolved or skipped entry.

By default the unencrypted local file is
`runs/desk/forecasts.scanner.sqlite3`. It is separate from personal forecasts.
Using `--journal runs/other/trial.sqlite3` creates a new scanner file at
`runs/other/trial.scanner.sqlite3`. Keep both files private. Only public market
and price requests leave this computer.

Run an independent read-only calculation from the repository root.

```bash
uv run --locked python experiments/audit_scanner.py
```

The audit reconstructs probabilities from the saved model inputs, walks both
stored entry books with decimal arithmetic, checks the timing and threshold,
and reconciles the paper ledger. It also reports the same fills under twice
the allowance as a sensitivity check. It cannot independently recreate
the historical feeds, validate the saved resolution against new data or
prove that displayed liquidity was actually attainable.
