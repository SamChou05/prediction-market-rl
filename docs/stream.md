# Record one public Bitcoin market

A one-second book snapshot can miss trades between decisions. This recorder
pairs the visible bid and ask with the public Up trades that arrived during
each interval. The resulting tape lets you ask how often a price crossing
and a reported trade would agree about a hypothetical fill.

## A short capture

From the project root, install the optional WebSocket client and choose a
fresh output path. This example uses the current five-minute UTC window.

```bash
uv sync --extra stream
start=$(( $(date -u +%s) / 300 * 300 ))
uv run --extra stream python -m pmrl.stream --start "$start" --seconds 5 --out "runs/stream/$start.jsonl"
```

The recorder makes one public market metadata request and one public market
subscription. It has no account credentials, order functionality or user
channel. It never subscribes to another event automatically. A request near
expiry may yield fewer frames or fail if no usable book arrives.

- `--start` is a multiple of 300 in Unix **seconds**. The process accepts a
  current event or one starting within 30 seconds.
- `--seconds` is an integer from 1 through 300. The session ends by the event
  cutoff. The first decision is due about 900 ms after subscription or the
  market start, whichever is later. Subsequent decisions are due every second.
  The actual local clock determines the recorded times. Missed decision
  slots stay missing.
- `--out` names a new JSONL tape. A sibling `.metadata.json` file records the
  verified market, requested length, first and last frame times, decoded
  message bytes and counts of frames, usable books, prints and gaps.
  Neither output is overwritten. The summary status starts at `recording`,
  becomes `complete` on a bounded run with a book, or `failed` on an error.
  Inspect the counts even for a completed run.

The market lookup checks the slug `btc-updown-5m-<start>`, exact UTC start
and end, active order book, distinct Up and Down tokens, condition ID,
minimum size and tick. It locates the Up token by outcome label using
[Gamma's market-by-slug response](https://docs.polymarket.com/api-reference/markets/get-market-by-slug).
The initial live book can supply a more current tick than Gamma. Each
recorded book carries its effective tick.

## Read the tape offline

Set the path in this example to your completed recording. The reader needs
only the base package. It checks the tape in file order and raises an error
with the line number if a frame fails validation.

```python
import json
from pathlib import Path
from pmrl.stream import read_frames

path = Path("runs/stream/example.jsonl")
meta = json.loads(path.with_suffix(".metadata.json").read_text())
if meta["status"] != "complete":
    raise ValueError("Incomplete capture")

frames = list(read_frames(path))
print("Observed books", sum(f.book is not None for f in frames))
print("Broken intervals", sum(f.gap_before for f in frames))
print("Up prints", sum(len(f.trades) for f in frames))
```

A [frame](../src/pmrl/flow.py) combines a decision and the interval that just
ended. All timestamps in the tape are Unix **milliseconds**.

| Field | Meaning |
| --- | --- |
| `timestamp_ms` | Local decision time in the half-open event window, strictly increasing |
| `book` | Best Up bid, ask, quantities, tick and token at that decision, or null if unusable |
| `book_received_ms` | Local receipt time of the latest book update applied |
| `book_source_ms` | Exchange timestamp of that update, retained separately |
| `trades` | Up prints received after the prior decision through the current decision, in receipt order |
| `gap_before` | The preceding interval cannot support a fill inference |

The nested book uses the decision timestamp and leaves `source_ms` empty.
Each trade contains only `received_ms`, `source_ms`, `price`, `size` and
`side`. Equal-millisecond prints keep their original order. Transaction
hashes, account data, full depth and raw messages are discarded.

**Which print belongs to a quote?** A decision at 12:00:01.000 can first use
a trade received at 12:00:01.300 in the next frame. With 250 ms of assumed
latency, an exchange stamp of 12:00:01.100 is too early to establish a fill
even though the message arrived later. Never sort a print back into a
decision that preceded its arrival. The [prospective protocol](../experiments/stream-protocol.md)
also excludes execution evidence stamped later than the decision frame.

## Gaps, resets and failures

The recorder follows the [public market channel and book sequence protocol](https://docs.polymarket.com/market-data/realtime-data).
A full snapshot replaces local depth. Each Up change replaces the quantity
at one price. Zero removes it. Complementary Down changes are ignored.

- Covered sequence numbers and older snapshots cannot undo applied changes.
  A gap, epoch switch, lost sequence number, tick change or disagreement with
  the reported best prices invalidates the book. Wait for a fresh full
  snapshot before using it again. An initial unnumbered snapshot cannot
  certify continuity until numbered updates begin.
- Near expiry the Up book can lose one side, especially near 0 or 1.
  Such frames carry a null book even if fresh prints keep arriving. Never
  fill in an absent price with 0, 1 or the last visible quote. Review
  `counts.one_sided_frames` and the time of the last usable midpoint.
- A missing side, crossed prices, invalid grid, stale book or decision gap
  over 1,500 ms blocks matching. The recovery frame is flagged after a
  missing book. Keep the existing inventory and cancel prior hypothetical
  quotes across such intervals. A new valid book can inform the next quote.
- Receipt time controls chronology. Exchange clocks can read slightly
  ahead. The collector permits at most 1,000 ms of lead and rejects stale
  events over 2,000 ms old. It preserves both clocks without shifting
  timestamps. A book already received at the decision can have a forward
  exchange stamp. `counts.forward_book_stamps` counts these frames. They
  can inform a quote but cannot establish a preceding execution. Missing
  counter entries mean zero. The clock limits are experimental choices.
- The client sends text `PING` every 10 seconds and requires a `PONG` within
  five seconds. Disconnection, bad messages, excessive clock drift or a
  missing heartbeat ends the attempt. The process never silently reconnects.
  It reserves one 1 MiB message of headroom under the 250 MiB limit for
  decoded WebSocket payloads. Completed frames are flushed individually.
  Failed or interrupted files can still help diagnose the attempt.

Book sequence numbers cover book changes. They cannot prove that every trade
print arrived. Public prints also leave your counterfactual queue priority
unknown. Compare different fill assumptions and report missing coverage
alongside any simulated results.
