# Five-minute crypto archive

This optional converter prepares historical books for data-quality checks.
It runs no policies. From the project root, install the archive extra and run
the converter once online, then verify the saved data offline.

```bash
uv sync --locked --extra archive
.venv/bin/python -m pmrl.archive
.venv/bin/python -m pmrl.archive --offline
```

Add `--extra deep` to the sync command if you also use the neural models.
Keep the outputs local in ignored `runs/archive/`. The adapter reuses identical
files and refuses to overwrite differing ones. Use `--output runs/archive/fresh`
for an independent download.

## What survived the checks

Verified 2026-12-27 UTC. The [pinned release](https://doi.org/10.5281/zenodo.22084977)
samples resolved contracts across eight cryptocurrencies on August 21–24, 2026.
The file contains 167,941 rows from 471 markets. Only **Up** (YES) enters replay.
Down represents the complementary exposure to the same event.

| Up-token rows | Count |
| --- | ---: |
| Read | 83,973 |
| Before the five-minute window | 9,731 |
| At or after the cutoff | 232 |
| Missing a side | 14,016 |
| Locked or crossed | 2,613 |
| Isolated valid rows with no interval to replay | 8,452 |
| Written | 48,929 |

There are **3,976 segments from 320 markets in 257 distinct time windows**.
The other 151 markets contribute no consecutive usable pair. No segment covers
all 300 seconds. The longest has 286 rows. Coverage favors more active markets.

The [collector](https://zenodo.org/api/records/22084977/files/README.md/content)
records changes sparsely. A missing second may represent an unchanged book.
We split at every missing second, bad row, time reversal or inferred grid change.
The 11,229 gaps and 14 grid changes mark boundaries without discarding more
rows. Each file has at least two consecutive samples. No prices are filled in.

## Using the manifest

- `raw/updown_5m.parquet` stays separate. DuckDB reads the local file in source
  order within each market and never selects either winner column.
- `manifest.json` lists `tapes` with relative paths, `market_slug`, `market_id`,
  `event_id`, `underlying`, `token_id`, `rows`, `tick_size` and clocks. All
  `*_ms` fields are Unix milliseconds. `start_ms` and `end_ms` are the first and
  last included captures. The session includes `session_start_ms` and excludes
  `session_end_ms`.
- `offset_steps` counts seconds from the actual session start to the first
  capture in the segment. For zero-based row `i`, use
  `time_left = 1 - (offset_steps + i) / 300`. A segment starting at second
  115 has 185 seconds left. The tape alone cannot tell replay to apply this
  offset. Never use the number of future valid rows as the horizon.
- Each `tapes/*.jsonl` contains only [BookSnapshot](contracts.md#books-and-replay)
  fields. The best bid and ask use shares at those levels. `source_ms` is null
  because exchange update time is unavailable. The adapter assumes a 0.01 grid
  when all current levels fit it and 0.001 otherwise. It rejects deeper precision.
  This estimate can miss tick changes.
- Only `markets[market_slug].settlement` in the manifest carries the verified Up
  payout (0 or 1). Keep that lookup outside observations. A segment ending early
  does not imply settlement. Never settle the same inventory repeatedly.

Keep all segments of each market together and group simultaneous markets by
`session_start_ms` when splitting by time. A segment count greatly overstates
the number of independent events. Decide eligibility, weighting, inventory
handling at gaps and terminal marking before evaluating any strategies.

## Provenance

Adapted locally from PolyOrderbooks, [Polymarket Crypto Up/Down Order Books,
v1.0.1](https://zenodo.org/records/22084977), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes include selecting Up, extracting top-of-book quotes, inferring ticks
and splitting contiguous intervals. The [published file metadata](https://zenodo.org/api/records/22084977)
matched the initial download. Every run checks 14,249,234 bytes and the SHA-256
pinned in [archive.py](../src/pmrl/archive.py).

The first run also makes 12 public [Gamma market queries](https://docs.polymarket.com/api-reference/markets/list-markets)
of at most 40 slugs and 700,000 bytes each. All 471 markets matched on session
boundaries, tokens and binary settlement at verification. The converter uses
Gamma's closed, resolved records with unambiguous prices. A second pinned
digest verifies the selected reference fields on download and on offline reads.
Any mismatch stops conversion.
