# Replay a recorded Bitcoin market

From the project root, after `uv sync --locked`, run these commands. The first
run fetches one public file. The second verifies the local copy without network
access. The last command replays one token with the fixed quoting rule.

```bash
source .venv/bin/activate
python -m pmrl.history
python -m pmrl.history --offline
pmrl replay runs/history/3534492-yes-001.jsonl --config configs/btc-sample.json --policy fixed --max-gap-ms 1000
```

## What to expect

Checked on 2026-12-27 UTC. The file holds 600 rows from one five-minute
[market](https://gamma-api.polymarket.com/markets/3534492). Each token has
277 usable one-second observations on 2026-08-13, from 04:50:00 through
04:54:36 UTC. Both books became one-sided for the last 23 seconds. The
adapter excludes those 46 rows. Replay marks inventory at the last usable
midpoint and leaves settlement unset.

| File under `runs/history/` | Contents |
| --- | --- |
| `3534492-yes-001.jsonl` | Up token, first bid 0.47 for 67.3 shares and ask 0.48 for 18.3 |
| `3534492-no-001.jsonl` | Down token, the other side of the same event |
| `manifest.json` | Source, license, checksum, exclusions and tape list |
| `raw/polymarket_btc_5min_l2.jsonl` | Verified original, including future labels. Keep out of replay. |

Each tape covers a single market, token and contiguous interval. Replay each
file separately. One-sided, locked, crossed, malformed and non-increasing
rows close a segment. Missing seconds start a new segment. A row with no
reliable market or leg closes all active segments. The adapter preserves
arrival order, never interpolates, and writes only [BookSnapshot](contracts.md#books-and-replay)
fields. The winner never enters observations.

The adapter assumes a **0.01 tick** because the archive omits tick history and
all accepted quotes fit this grid. Capture time becomes Unix milliseconds.
Exchange update time is unknown, so `source_ms` stays null. Repeated levels
could reflect stale captures. The [replay model](replay.md) estimates fills.
These two complementary tapes represent one event and cannot establish
out-of-sample performance.

## Source and verification

Adapted locally from PolyOrderbooks, [Polymarket BTC 5-Minute Historical L2
Order Books](https://huggingface.co/datasets/polyorderbooks/polymarket-btc-5min-historical-l2/blob/25d091ea919f44c479f6eb1871a2062d64a779ca/README.md),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include
selecting best prices and their share sizes, converting timestamps and
splitting the rows into valid intervals. Keep the data in ignored `runs/history/`.

The adapter checks the pinned revision's 2,010,996-byte limit while reading
and verifies exact size and SHA-256 before caching or parsing. The digest is
`d6cfc0e388f31d810b752c67f2e363150330cb422915fd107503268a5ca3e6c2`.
Identical reruns reuse existing files. If an existing file differs, use
`--output runs/history/fresh` to preserve it and create a separate copy.
