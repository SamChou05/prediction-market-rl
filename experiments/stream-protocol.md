# Prospective print and quote comparison

Registered 2026-12-27 09:24 UTC before any scheduled session. The earlier
[historical study](archive-protocol.md) selected fills using adverse price
moves. This small prospective test asks how sensitive the result is to
replacing that rule with contemporaneous public trade prints. We cannot
observe our actual queue position or hypothetical market impact.

## Data collection

Request the five-minute Bitcoin Up token beginning at each UTC hour from
**10:00 through 17:00 on 2026-12-27**, inclusive. Eight planned attempts.
Use the public market channel, store compact frames on a local one-second
clock, and keep only the Up book and anonymous Up trades. No order placement.
Each attempt ends by the session cutoff and has a decoded traffic ceiling.
Record failures, including incomplete sessions. No replacements or extensions.
Read the final public market metadata separately. Settle only when identities,
timestamps and the resolution agree. Otherwise report only midpoint P&L.

## Policies and timing

Use fixed, inventory and the three ordinary seed 11 models in
[examples/policies](../examples/policies/README.md). This is a teaching
diagnostic using the same examples, not another model selection sample.
Each order is five Up shares. Set the inventory cap to 25 shares so normalized
inventory follows the same scale as one share against a cap of five. Use
zero hypothetical fees to isolate execution. Use the predeclared 300-second
session clock and compare **settled dollars per market** separately from the
last usable midpoint value. Do not compare raw dollars to the one-share
historical results. Report positions and fill counts as well.

For each eligible frame, issue new quotes after resolving the previous
interval. No fills across broken coverage, missing books or a changed grid.
Require both receipt time and exchange stamp strictly after the activation
boundary. Exclude prints stamped later than their decision frame. Never
sort future prints back into earlier intervals. Use 250 ms as the illustrative
delay and 0 or 500 ms as sensitivities. Examine these execution assumptions.

- **Snapshot cross.** Apply the archive rule to the same observed books.
- **Print through.** Require a taker to trade strictly through a quote.
- **Displayed queue.** At the best price, consume displayed depth ahead
  before crediting equality. A quote behind the best price requires a trade
  through it. The assumption ignores cancellations ahead of us.
- **Front of queue.** Allow an equal-price trade with no volume ahead. This
  optimistic diagnostic illustrates the importance of priority.

Apply size guards in all cases. The last three are scenarios based on reported
aggressor volume. They cannot recover the matching engine's counterfactual fills.

## Reporting

Include all planned attempts and their data-quality status. Primary descriptive
summaries use completed sessions with at least 240 valid book frames. Report
the count and separate incomplete or sparse sessions. For each admitted market
compare fill counts, open exposure and midpoint changes across assumptions.
For the subset with confirmed resolution, average settled P&L equally across
events. The sample is too small for a profitability or significance claim.
