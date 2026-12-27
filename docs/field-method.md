# Stress-test paper fills on one recorded market

A recorded bid and ask reveal where an order might have traded. We do not
observe our place in the queue or the trades between samples. This exercise
asks how much the apparent result depends on data quality, the fill rule and
the value of any open position.

## Run a comparison

From the project root, after `uv sync --locked`, try the synthetic tape.
The script reads one file and prints one JSON object. It has no network or
account functions.

```bash
.venv/bin/python experiments/field.py data/examples/synthetic.jsonl \
  --steps 12 --latency-ms 0 4900 --max-age-ms 5000 | .venv/bin/python -m json.tool
```

In the first scenario, look at `scenarios[0].policies.fixed`. Five inferred
fills leave one share worth 0.39 at the midpoint. The marked P&L of −0.05
would become −0.44 or +0.56 at the two possible payouts. With a 4,900 ms
delay, the next update falls exactly on the activation boundary, so no
orders qualify. The difference comes entirely from our modeling assumptions.

Use a planned session horizon and gap threshold appropriate for the source.
For example, a ten-hour recording planned at five-second intervals has
7,200 observation slots. Substitute an existing recording path.

```bash
.venv/bin/python experiments/field.py runs/field/hearts.jsonl --steps 7200
```

For the [pinned BTC sample](data-research.md), the intended five-minute
session has 300 one-second slots. Use one contiguous fragment and one token
at a time. The preparation command fetches the public sample if needed.
Use `--offline` with that command to require a previously verified cache.

```bash
.venv/bin/python -m pmrl.history --output runs/history
.venv/bin/python experiments/field.py runs/history/3534492-yes-001.jsonl \
  --steps 300 --max-gap-ms 1500 --max-age-ms 60000
```

The included archive converter can produce fewer rows than planned when
a side disappears. Check its manifest for exclusions. Complementary tokens
share one underlying event and can mirror each other. Count them as one
market when assessing independent evidence.

To include a learned policy, pass an existing Q-learning, DQN or PPO JSON
checkpoint. This example uses a model from the [training protocol](../experiments/protocol.md).

```bash
.venv/bin/python experiments/field.py runs/field/hearts.jsonl --steps 7200 \
  --model runs/primary/models/q-8192-11.json --latency-ms 0 250 1000 \
  --max-age-ms 5000 60000 --max-gap-ms 8000
```

### Settings

| Flag | Default | Meaning |
| --- | --- | --- |
| `--steps` | 60 or the model horizon | Number of planned observation slots used for the policy clock |
| `--max-gap-ms` | 8000 | Cancel old quotes after a longer receipt interval, or whenever the recorder flags a break |
| `--max-age-ms` | 5000 and 60000 | Maximum allowed age of the source update at receipt |
| `--latency-ms` | 0, 250 and 1000 | Delay before a paper quote can be active |
| `--model` | Omitted | Evaluate one saved policy alongside the fixed and inventory rules |

The grid pairs each distinct delay with each distinct age limit. All policies
share the checkpoint's order size, inventory cap and fee when a model is
provided. Otherwise they use the [default settings](../src/pmrl/spec.py).
Prices use the recorded tick. Inference is deterministic. Never select a
checkpoint using a tape that will serve as a final evaluation.

Set the horizon before inspecting the end of an unknown session. Each
record advances the policy clock by one slot, including stale observations.
A tape with N rows has at most N − 1 intervals in which a prior quote could
fill. Skipped polls do not advance the clock, which can make a long capture
drift from elapsed wall time. The time feature reaches zero after the
planned slots and stays there. Check `decisions_past_horizon`. Separate
fragments restart the clock, inventory and cash.

## Read the JSON

**First check coverage.** The `tape` object summarizes all observations before
filtering. `interval_ms` and `source_age_ms` report median, 95th percentile
and maximum using linear interpolation for percentiles. A missing
distribution is `null`. `unknown_source` counts rows without server time.
`distinct_source_ms` counts unique known timestamps, which can change without
any visible price or depth update. `source_regressions` counts updates older
than the greatest previously seen server time. `price_changes` compares the
bid and ask with the preceding row. `depth_only_changes` counts size changes
when both prices stayed fixed. These comparisons include transitions across
gaps. The engine cancels old quotes across such breaks.

For each scenario, check `status`, `decisions` and `stale`. A `stale_end`
uses a carried-forward mark. An `all_stale` scenario has no usable mark and
reports `null` for marked P&L. Rows without server time use receipt time for
activation. Their true age is unknown, so varying the age limit cannot
filter them. With exactly one-second sampling and no server timestamps, a
1,000 ms delay blocks every crossing by construction. This sensitivity
reflects the temporal resolution of the recording.

**Then examine execution.** The [replay engine](replay.md) credits a fill
only if the opposite best price moves strictly through the old quote after
activation and enough shares are visible. A price equal to the old quote
counts in `touches` before any delay or depth check. The script applies
those checks separately to select plausible touch candidates. These
candidates never change cash, inventory or subsequent policy decisions.
Adding candidate counts to fills would ignore how a changed position alters
later quotes.

For both `markouts.through` and `markouts.touch`, the script measures a
signed price change per share, before fees, after the replay is complete.

- A buy's markout is the midpoint minus the earlier quote price. A sale's
  markout reverses the sign.
- `mean_now` averages over `n` qualifying events using the book at detection.
  A negative value is mechanically expected because the opposite best price
  reached or passed our quote.
- `mean_next` averages over `n_next` events using the following row's
  midpoint and the same earlier quote. It excludes the final row and
  transitions into a stale observation, gap or tick change. It can include
  an unchanged book. The horizon is one sample, which can vary in duration.
  Empty groups have `null` means.

**Finally examine inventory.** `marked_pnl` equals cash after fees plus
signed inventory times the latest usable midpoint. `pnl_if_zero` and
`pnl_if_one` value the same position at each possible binary payout for
the recorded token, including when that token is the NO leg. Neither value
asserts an outcome. The spread between the two values in absolute dollars
equals the final absolute position. Check `max_abs_inventory` for the peak
exposure during the session. These P&Ls exclude the training risk penalty.

## Reproduce a run

Save the input file, report, exact command and repository revision. The
report records a SHA-256 digest of the validated observations, serialized
one per line as compact sorted-key JSON with default fields and a trailing
newline. The optional model digest covers the original checkpoint bytes.
An active recorder may append more rows during analysis. Each grid reads
the same in-memory sequence once captured. For exact replication, work from
a closed tape or retain the prefix identified by row count and digest.
Empty, mixed-token, malformed and out-of-order tapes fail with a nonzero
exit code. No rows are silently reordered or used to train the policy.

## Measure coverage before simulating a policy

Use the same recorded file to count the pairs that could supply execution
evidence. For a five-second recording, run this command.

```bash
.venv/bin/python experiments/field_coverage.py runs/field/hearts.jsonl | .venv/bin/python -m json.tool
```

Compare price changes across gaps and consecutive observations. A gap can
span extra time or occur during rapid market activity. Either can affect
the number of missed price changes. The tape cannot reveal rejected polls
after the last valid row. Keep the collector log for the termination reason.

The script counts strict price crosses before applying quote choice, visible
size or inventory limits. It then filters for fresh observations on both ends,
an unchanged tick and the source time of the following book. If the number of
timely pairs changes but the number of qualifying price moves stays constant,
similar fills across latencies give little evidence about faster execution.

See the [completed two-market example](../results/field.md) for coverage, timing and hold-to-payout calculations.
