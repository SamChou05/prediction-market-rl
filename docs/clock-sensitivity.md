# How much do two clocks change a simulated fill?

Suppose a bid goes live at 1,250 ms. You receive a new book at 1,999 ms.
It shows an ask below your bid. A decision is due at 2,000 ms, but the
message bears the exchange stamp 2,005 ms. Should the trade count?

The [prospective study](../experiments/stream-protocol.md) requires both
timestamps to fall after activation and no later than the next decision.
This book is visible to the policy because it arrived locally. Its stamp
disqualifies it as evidence of execution. A public print with those same
timestamps would also fail the execution test.

## Why examine a second rule?

During the first scheduled session, **249 of 261** observed books had an
exchange timestamp beyond the local decision. This motivated a separate
exploratory check at 10:09 UTC on December 27. The primary study and its
admission rules remain unchanged. All timestamps here come from the public
messages and the local process. We have no independent measurement of the
difference between the clocks.

For this check only, cap the exchange stamp at the recorded receipt time.
In the example above, both clocks now read 1,999 ms, so the updated book
can support a fill if the order and displayed volume qualify. A message
received at 1,999 ms with an old stamp of 1,100 ms still fails. A message
received at 1,240 ms also fails, whatever the exchange stamp. A message
received after 2,000 ms cannot enter the frame.

The check preserves the original observations and their order. It never
moves messages, repairs gaps or infers missing data. It can change later
actions through the inventory carried after simulated fills. Both versions
use the same [execution assumptions](prints.md). Neither can establish what
would have traded.

## Reproduce on local recordings

After completing and verifying the planned schedule, save both analyses
in fresh locations. The recorded data stay local.

```bash
.venv/bin/python experiments/stream_score.py --root runs/stream --out runs/stream-study
.venv/bin/python experiments/clock_check.py --root runs/stream --primary runs/stream-study --out runs/clock-sensitivity.json
```

Compare the groups with matching policy, rule and delay. Start with the
fixed rule and a 250 ms delay. In the first session alone, the strict
snapshot screen yielded four fills and the receipt cap yielded 99. The
strict trade-through rule yielded 25 with either clock assumption. A high
event rate makes it likely the most recent book arrived very close to a
decision boundary. A trade can qualify earlier in the same interval.
The differential effect is a reason to check time coverage before drawing
conclusions from a comparison of execution rules.

Look at `coverage` before comparing fills. The denominator for books is
the number of consecutive, usable intervals. For trades, count individual
prints in those same intervals. An idle policy counts evidence that passes
both clocks before any price or volume checks. Of the 259 usable intervals
in the first session, just 12 passed the original book clock check and all
259 passed the capped version. Of the 1,414 prints in those intervals, 1,102
passed the original check and 1,108 passed the capped version. These counts
use 250 ms. They measure available evidence, regardless of what was quoted.

Capping the stamp leaves the **earlier** of the two times unchanged. It
only relaxes the test against the frame's closing time. This is a way to
test a filter, without estimating an exchange clock offset. The timestamp
of the latest book update may describe a change at a deeper price. It
cannot identify when the best ask first crossed the bid. The script
requires the unmodified replay to reproduce the primary group results
before computing the sensitivity.
