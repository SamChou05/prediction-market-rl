# Historical execution diagnostic

Fixed on 2026-12-27 at 08:55 UTC, after checking the coverage of the archive
and before evaluating any policies on it. We previously examined one separate
August 13 Bitcoin event. It is outside this archive.

## Question

How do the frozen simulator policies behave when quotes are exposed to
historical prices under a strict, hypothetical fill rule? Our aim is to
understand distribution shift. A historical book supplies no proof that a
particular passive order would have executed.

## Data and accounting

Use the five-minute file in [PolyOrderbooks v1.0.1](https://doi.org/10.5281/zenodo.22084977).
Count each market once, using only the Up outcome. The file has 471 markets.
Of those, 320 have at least one contiguous pair of valid observations during
the scheduled session. Include **all 320**, even markets with no inferred fills.
Report coverage and omissions. The remaining 151 have insufficient usable data.
Market coverage is uneven, so also show a sensitivity subset of markets with at
least 150 retained seconds. Report how many prior quotes actually had a usable
next observation. Do not weight P&L by the number of snapshots.

Carry cash and inventory across all segments of the same market. Never fill
across a segment boundary. Reset the price change feature after a break. The
time-left feature uses elapsed seconds since the verified session start, with
300 seconds per session. Every quote is good for one observed interval.
Require the next opposite price to pass strictly through the prior quote,
with sufficient displayed size and a valid unchanged tick grid. Hold remaining
inventory to the independently checked 0/1 outcome, revealed only after replay.
Also record the final available midpoint valuation. No agent sees winner fields.

## Comparisons

Use idle, fixed, inventory and all five fits for each full-budget algorithm
in the [amended simulation study](protocol.md). Use the same one-share order,
five-share inventory cap and zero fee as in simulation. Compare a hypothetical
$0.005 per filled share as an accounting sensitivity. Policies do not observe
cash or fee, so an extra fixed fee changes only earnings. These quantities
and the ability to short are modeling choices. They do not model venue limits.

Report average settled P&L per market, P&L at the last usable midpoint,
fees sensitivity, fill count, no-fill share, absolute exposure at settlement
and the difference from inventory. Average across fits within each market
before comparing policies. Include results by asset. Do not infer an
independent sample from correlated events, policy fits or nearby timestamps.
No formal significance claims. The risk penalty accumulates per observed
interval in replay and has no consistent wall-time interpretation across
gaps. Exclude it from the historical performance measures.

One-second book sampling lacks exchange event times. Any latency below one
second would pass the same observed time check, and a delay of one second
would eliminate all fills on these contiguous pairs. Report this mechanical
sensitivity separately. Keep this archive out of training and model selection.
