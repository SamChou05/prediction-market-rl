# Can trade prints confirm historical fills?

**No reliable one-second alignment.** Polymarket matches orders offchain and
[settles them later on Polygon](https://docs.polymarket.com/concepts/order-lifecycle).
The [public trades schema](https://docs.polymarket.com/api-reference/feeds/list-trades.md)
timestamps the settlement block in Unix seconds. The [archive](archive.md)
timestamps sparse book captures. Neither tells when the matching engine
processed a trade relative to a particular capture. The CLOB
[account trades schema](https://docs.polymarket.com/api-reference/trade/get-trades.md)
includes match times but requires authentication and covers the caller’s trades.

## Public checks on 2026-12-27 UTC

I selected the longest retained BTC, BNB and DOGE segments in
`runs/archive/manifest.json`. For each market I read the newest two 12-row
pages, capped at 48,000 bytes per request. All three had more pages.
No wallet or profile data was retained.

| Market and Gamma record | Up buys / sells | Up prints sharing a second with a retained Up snapshot | Latest block relative to cutoff, either leg |
| --- | ---: | ---: | ---: |
| [btc-updown-5m-1787432100](https://gamma-api.polymarket.com/markets/3767988) | 1 / 0 | 0 of 1 | +106 s |
| [bnb-updown-5m-1787517300](https://gamma-api.polymarket.com/markets/3786785) | 9 / 5 | 11 of 14 | −29 s |
| [doge-updown-5m-1787445600](https://gamma-api.polymarket.com/markets/3771427) | 7 / 9 | 11 of 16 | −47 s |

DOGE’s 16 Up prints occupied seven block seconds. Equal seconds cannot
establish ordering. The cutoff differences cannot estimate settlement latency.
These tail samples measure neither full-session volume nor fill probability.
Use these prints for aggregate flow only. The strict crossing scenario selects
adverse moves through quotes and can miss executions at an unchanged price.

## Reproducing the lookup

- Map Gamma’s `conditionId` to `condition_id`. Pair `outcomes` with
  `clobTokenIds` by index and match string `token_id` exactly. All 72 prints
  agreed. Keep only Up for these tapes. A Down print alone cannot establish
  which resting Up order traded.
- Request `GET https://data-api.polymarket.com/v2/trades?condition=<conditionId>&taker_only=true&limit=12`.
  BUY and SELL describe the taker. Price is USDC per share, size is shares.
  The default minimum is 0.01 shares. Including maker rows duplicates exposure.
- [Repeat identical filters](https://docs.polymarket.com/api-reference/feeds/list-trades.md)
  with `cursor=pagination.next_cursor` while `has_more` is true. BNB and DOGE
  had ties across page boundaries. The cursor handles those ties. Condition
  queries ignore `start` and `end`, so apply time filters locally.

## Prospective capture

Connect to the [public market channel](https://docs.polymarket.com/api-reference/wss/market.md)
at `wss://ws-subscriptions-clob.polymarket.com/ws/market`. Send
`{"type":"market","assets_ids":["<Up token ID>"],"initial_dump":true}`
and text `PING` every 10 seconds.

1. Log `market`, `event_type`, exchange `timestamp` in milliseconds, UTC receipt
   time, monotonic arrival order and connection ID. Preserve order inside batches.
2. Replace each `asset_id` book from `book.bids` and `book.asks`. For each
   `price_changes[]` entry on `price_change`, set the asset’s BUY bid or SELL ask
   at `price` to absolute `size`. Zero removes it. Apply `new_tick_size` on
   `tick_size_change`.
   Check [epoch and seq](https://docs.polymarket.com/market-data/realtime-data)
   when present. After a gap, restart or disconnect, suspend quotes and resubscribe
   for a fresh book.
3. Record `last_trade_price` fields `asset_id`, `side` (taker), `price` and
   `size` separately. Event timestamps cannot establish exact match order. Book
   sequences cannot certify trade completeness. Replay in receipt order. After
   simulated latency, count SELL prints against bids and BUY prints against asks
   only at eligible prices. Limit potential fills by trade size and test several
   queue assumptions. Actual priority remains unknown.
