# What does your forecast cost?

Use the paper desk to ask two questions separately. How well do you predict
outcomes compared with the market? Would the displayed prices and fees have
left room for a profit? A good probability estimate can still be too expensive
to act on.

## Open the desk

From the repository root with [uv](https://docs.astral.sh/uv/) installed, run

```bash
uv run --locked pmrl desk --open
```

On macOS you can double-click **Open Market Desk.command** in the project
folder. Keep that terminal open while using the desk. Press **Ctrl+C** there
to stop it. If the default port is busy, use `--port 0 --open`. The local
address appears in the terminal. A browser refresh fetches a new list,
and does not restore an unsaved draft.

1. Search for a topic, numeric market ID, hyphenated slug or Polymarket
   event URL. Select a question and read **Resolution rules**. The listed
   end is a date from the feed. Use the rules to understand the cutoff,
   source of truth and exceptions.
2. Choose the outcome, including the correct team or direction. Enter your
   probability for **that outcome** as a percentage. The desk leaves it
   blank until you supply it. Switching outcomes clears the forecast and note.
3. Click different share counts under **Compare sizes**. Watch how many
   asks the order consumes and whether the break-even probability changes.
   Check the cost of an immediate sale too.
4. Record a reason you can assess later. **Refresh** keeps your inputs for
   the same outcome. Check the new prices before **Log paper forecast**.
   The journal locks the first entry on either side of that contract.
5. In **Forecast journal**, use **Estimate exit** for a fresh estimate of
   proceeds from selling the entire position into current bids. The position
   stays open. Use **Check outcomes** after settlement to score it. **Export
   CSV** includes your notes, predictions, entry assumptions and scores.

## A 52% forecast can have negative expected profit

This example uses invented weather contracts and a sample 4% fee parameter.
The best bid is 48¢ and the best ask is 50¢. Their midpoint is 49%.

![Fictional rain example showing the asks, estimated fees, entry cost and break-even probabilities for four sizes](desk.png)

| Shares | What the displayed offers cover | Entry including fees | Break-even | Expected profit at 52% |
| ---: | --- | ---: | ---: | ---: |
| 5 | 5 at 50¢ | $2.55 | 51% | +$0.05 |
| 100 | 40 at 50¢ and 60 at 52¢ | $52.20 | 52.199% | −$0.20 |
| 1,000 | Four price levels | $541.86 | 54.186% | −$21.86 |
| 10,000 | Only 2,390 available | — | — | — |

For 100 shares, the gross cost is $51.20. The estimated entry fee adds
about $1.00. A win pays $100 and a loss pays $0. At your assumed 52%,
the expected payout is $52, which falls about 20¢ short of the cost.
Selling immediately at 48¢ instead would return about $47 after fees,
a round-trip loss of $5.20. These are different scenarios.

## What the estimates assume

The public [order book](https://docs.polymarket.com/api-reference/market-data/get-order-book)
is a snapshot. The desk shows seven levels on each side and calculates
with all available levels. It buys against the lowest asks first and sells
against the highest bids first. For a supported schedule the estimated
[taker fee](https://docs.polymarket.com/trading/fees) at each level is
`shares × rate × price × (1 − price)` with price in dollars. The estimate
sums these values before rounding for display. A market marked fee-free
uses zero. Missing or unsupported schedules suppress all-in estimates.
Insufficient depth on one side prevents a full-size estimate for that side.

- **Break-even** is entry cost including fees divided by shares, assuming
  a $1 or $0 payout. Expected profit equals your probability times shares
  minus that cost. Leaving the probability blank hides expected profit.
- **Immediate round-trip loss** uses both sides of the same snapshot. The
  journal's **Estimate exit** fetches a later book and current fee schedule
  to compare net proceeds with the original entry cost.
- **Freshness** is bounded. A forecast needs both sides, a supported fee,
  a full buy at or above the minimum size, a book received less than
  30 seconds ago and a source timestamp less than 60 seconds old. The
  desk tolerates source clocks up to one second ahead at receipt. A
  refresh may return another old snapshot in an inactive book.
- **Execution** is hypothetical. Displayed size can vanish. The calculation
  ignores execution latency, credit and collateral constraints, venue
  rounding, rebates, funding costs and time until payout. Market search
  ranks up to 15 eligible matches from a limited set of results by reported
  24-hour volume. It cannot exhaustively screen all listings.

## What to measure

Choose a group of events and a rule for inclusion before logging them.
Keep the size fixed if you want to compare dollars per forecast. Track the
same events until they settle. **Check outcomes** checks up to 12 open entries
at a time, including unchecked entries first. The desk requires matching
contract identity, closed and resolved market metadata, and agreement on
the exact binary payout and winning token across Gamma and CLOB. Pending,
disputed, nonbinary and unverifiable outcomes stay unscored.

Each scored forecast contributes `(probability − outcome)²` to the average
Brier score. The journal computes the same score for the midpoint of the
chosen token **at entry**. Lower is better. Each forecast counts equally
for Brier. Paper profit instead adds dollars across resolved positions,
so larger sizes matter more. Related events and selective logging limit what
you can infer from a small sample.

The [RL experiments](../results/README.md) test passive quoting and
inventory management. This desk prices immediate trades using a probability
you supply. It never treats a trained action value as a win probability.
To connect the two, compare the round-trip loss here with the spread earned
by a simulated market maker that gets filled on both sides. Identify which
side pays for immediacy and what happens when only one order fills.

## Privacy and storage

The server binds to IPv4 loopback only. It makes public read-only requests
to Polymarket for discovery, books and outcome checks. Search terms and
market identifiers go to the public services. Personal probabilities, sizes
and notes stay on this computer. No wallet, credentials or orders are involved.

The local SQLite journal at `runs/desk/forecasts.sqlite3` contains your
original snapshot, assumptions and notes. Stop the desk before copying it
for backup. Use `--journal PATH` for a separate experiment. The file is
unencrypted. Keep it and CSV exports private. Anyone with access to your
local machine may be able to read them. The journal has no edit or delete
action in the UI. Anyone with file access can modify it.
