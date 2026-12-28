# First prospective scanner test

## Hypothesis

Can a public spot-price proxy identify directional five-minute contracts
with positive **realized paper profit after costs**? Test the fixed rule
`twap-proxy-v1` prospectively on BTC, ETH, SOL and XRP. Use one observation
per asset and five-minute start. Keep all skips and errors. Do not select
the best coin afterwards or count the four coins as independent bets.

## Freeze before observing outcomes

- Start with $1,000 in simulated cash and cap unresolved entry costs at
  $100. Use 10 shares per entry, no borrowing, no averaging down and
  no reinvestment beyond available cash.
- Aim to sample 120 seconds after each UTC five-minute boundary. A startup
  or delayed wake may enter before second 210. Never replay missed markets.
  Respect the recorded UTC observation dates, including outages.
- Restrict the test to active contracts with matching UP/DOWN token order,
  start and end, and the 60-second Chainlink TWAP rule. Confirm the current
  fee parameter with the order book service.
- Take a Coinbase USD last trade as the reference price. Use the mean of
  open, high, low and close of the minute before the start as the starting
  price proxy. Estimate volatility from 60 past one-minute log returns.
  Use a Gaussian log-price model, allowing for the final minute's averaging
  and a proxy error. Apply the same model to every symbol.
- Price both outcomes against displayed offers including depth, estimated
  taker fees and an additional 0.5¢ per share. Require two-sided quotes, a
  spread no wider than 5¢, a $1 pre-fee order minimum and sufficient depth.
  Select the higher expected net return per share and require at least 3¢.
- Freeze the forecast and side. Wait at least one second, fetch the book
  again and require a newer timestamp, full visible size and the same 3¢
  minimum advantage. Charge the delayed volume-weighted price, fee and
  penalty. Decline the simulated fill if any check fails. Treat the
  confirmation as a hypothetical limit on cost, with no queue guarantee.
- Hold until resolution. Credit only verified binary payouts from matching
  Gamma and CLOB records. Keep unresolved entries visible and unscored.

## Evaluation

Primary measure is mean net dollars per resolved paper trade versus $0
for sitting out. Report total profit, costs, unreturned capital, coverage
and skipped decisions alongside it. Compare forecast accuracy to the
decision-time midpoint on identical entries. Report an exploratory 95%
interval by bootstrapping whole UTC hours after 20 distinct hours with
resolved trades. Dependence can continue across hours.

Use the first 168 UTC hours from the first observation as the initial
review horizon. Include all outcomes from that cohort even if verification
takes longer. Do not tune this version in response to early performance.
Report missing coverage, unresolved exposure and the possibility that
Coinbase differs from Chainlink. A favorable early run cannot establish
that this strategy is profitable. A changed rule requires a separate ledger.
