# Historical Polymarket order books for replay

**Checked 2026-12-27 UTC** with small, unauthenticated reads of Polymarket International and public archives.

**Start with the free BTC sample, then record the public market feed.** I found no official downloadable history of binary-market depth snapshots or order book events in the [public data guide](https://institute.polymarket.com/data) or [prediction API index](https://docs.polymarket.com/_llms/en/api-reference/predictions.txt). [Get Book History](https://docs.polymarket.com/api-reference/get-book-history) covers perpetual futures. The legacy CLOB `/orderbook-history` returned HTTP 404 for the [February example](https://github.com/nautechsystems/nautilus_trader/issues/3635) with `limit=1`.

## What the official feeds tell us

- **Current depth.** For the Yes token of [market 559651](https://gamma-api.polymarket.com/markets/559651), [GET /book](https://docs.polymarket.com/api-reference/market-data/get-order-book) returned a `$0.001` bid and `$0.002` ask. The first ask was `$0.999`. Choose the highest bid and lowest ask numerically. Raw [GET /price](https://docs.polymarket.com/api-reference/market-data/get-market-price) returned the bid for BUY and ask for SELL. An [immediate buy](https://docs.polymarket.com/concepts/prices-orderbook) pays the ask. An immediate sale earns the bid. Prices are dollars per share and sizes are shares.
- **Live updates.** On [market 1107582](https://gamma-api.polymarket.com/markets/1107582), the [market WebSocket](https://docs.polymarket.com/api-reference/wss/market) delivered `book` sequence 2787748 then `price_change` 2787749. Replace the book on a snapshot. For each change, set that token’s BUY bid or SELL ask at the given price to the new total size. Zero removes it. In `last_trade_price`, side identifies the taker. Compare sequences within an epoch when available. [Resubscribe](https://docs.polymarket.com/market-data/realtime-data) after gaps and wait for a fresh snapshot.
- **History without depth.** Both [v2/prices-history](https://docs.polymarket.com/api-reference/markets/get-a-tokens-price-history) and [v2/trades](https://docs.polymarket.com/api-reference/feeds/list-trades) returned data in Unix seconds. Use aggregate prices only after `timestamp + resolution_seconds`. Trades default to the taker’s side and use block time. Neither reveals unfilled orders or queue position.

## Free third-party files

- **Small test.** A 24 KiB range read from the [pinned file](https://huggingface.co/datasets/polyorderbooks/polymarket-btc-5min-historical-l2/resolve/25d091ea919f44c479f6eb1871a2062d64a779ca/polymarket_btc_5min_l2.jsonl) in [PolyOrderbooks JSONL](https://huggingface.co/datasets/polyorderbooks/polymarket-btc-5min-historical-l2) returned HTTP 206. At 2026-08-13 04:50:00 UTC, Yes had 67.3 shares bid at `$0.47` and 18.3 offered at `$0.48`. Pairing [Gamma’s `outcomes` and `clobTokenIds`](https://gamma-api.polymarket.com/markets/3534492) by index and matching token IDs as strings confirmed Yes means Up and No means Down. Use these level sizes to test parsing.
- **Larger test.** [PolyOrderbooks v1.0.1](https://doi.org/10.5281/zenodo.22084977) reports 805 resolved crypto markets across August 21–24, 2026. A four-byte range read of the [five-minute file](https://zenodo.org/api/records/22084977/files/updown_5m.parquet/content) returned the Parquet header only. Its [README](https://zenodo.org/api/records/22084977/files/README.md/content) reports sparse captures, 16.9% one-sided and 3.24% locked or crossed five-minute rows. Credit PolyOrderbooks under CC BY 4.0 for either dataset.
- **Event files.** [PMXT v2](https://archive.pmxt.dev/docs/v2-data-overview) describes hourly WebSocket Parquet files. Its 2026-04-17 12:00 UTC example returned HTTP 403 here. Contents remain unverified.

## Replay safeguards

Follow [BookSnapshot](contracts.md#books-and-replay). Store local receipt or archive capture as `timestamp_ms` and exchange time as `source_ms` when known. Convert JSONL UTC strings and Parquet `captured_at` to Unix milliseconds, the raw CLOB book unit. Preserve arrival order and tick changes. Flag any assumed tick size when the archive omits it.

Count stale, one-sided and locked or crossed books. Suspend two-sided replay until a fresh valid book arrives. Never fill across a gap. Model latency, available size and [fees](https://docs.polymarket.com/trading/fees). A price touching a passive order does not establish its queue priority or fill.

Keep `resolved_winner`, `winner` and `is_winning_outcome` out of observations. Verify settlement separately. Split chronologically with both outcomes and related markets together. Results from a short sample of resolved crypto markets may generalize poorly.
