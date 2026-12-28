"""A Coinbase USD proxy for two 60-second Chainlink TWAPs. No fitted calibration.

The opening price is OHLC4 of the minute ending at the event start. We assume
zero-drift Gaussian log returns with constant volatility until expiry. The 2 bp
minute volatility floor and independent 2 bp proxy noise are assumptions, not
estimates of how closely Coinbase follows the settlement feed.
"""

import json
import math
import statistics
import time
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import httpx

_SIGMA_FLOOR = 0.0002
_PROXY_SD = 0.0002
_MAX_AGE_MS = 10_000


def _now() -> int:
    return time.time_ns() // 1_000_000


def _get(client: httpx.Client, url: str, params=None):
    request = httpx.Request(
        "GET", url, params=params, headers={"Accept": "application/json", "User-Agent": "pmrl/0.1"}
    )
    response = client.send(request, auth=None, follow_redirects=False, stream=True)
    try:
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > 256 * 1024:
                raise ValueError("Oversized Coinbase response")
            body.extend(chunk)
        received = _now()
        try:
            return json.loads(body), received
        except (ValueError, RecursionError) as exc:
            raise ValueError("Malformed Coinbase response") from exc
    finally:
        response.close()


def _positive(value) -> float:
    if type(value) not in (int, float, str):
        raise ValueError("Invalid Coinbase price or volume")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("Invalid Coinbase number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Expected a positive, finite Coinbase price or volume")
    return number


def _history(rows, start: int) -> tuple[float, float]:
    # Freeze the 60 close-to-close returns at the event boundary.
    if not isinstance(rows, list):
        raise ValueError("Expected Coinbase candles")
    bars = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 6 or type(row[0]) is not int or row[0] % 60:
            raise ValueError("Invalid one-minute Coinbase candle")
        stamp = row[0]
        if not start - 61 * 60 <= stamp < start:
            continue
        low, high, opening, close, _ = map(_positive, row[1:])
        if stamp in bars or not (low <= opening <= high and low <= close <= high):
            raise ValueError("Duplicate or inconsistent Coinbase candle")
        bars[stamp] = (low, high, opening, close)
    if len(bars) != 61:
        raise ValueError("Need 61 contiguous closed Coinbase candles")
    anchor = _positive(sum(bars[start - 60]) / 4)
    logs = [math.log(bars[t][3]) for t in sorted(bars)]
    return anchor, statistics.stdev(b - a for a, b in pairwise(logs))


def _ticker(data) -> tuple[float, int]:
    if not isinstance(data, dict) or not isinstance(data.get("time"), str):
        raise ValueError("Missing Coinbase ticker timestamp")
    stamp = datetime.fromisoformat(data["time"])
    if stamp.tzinfo is None:
        raise ValueError("Coinbase ticker timestamp needs a timezone")
    source = (stamp - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(milliseconds=1)
    price, bid, ask = (_positive(data.get(k)) for k in ("price", "bid", "ask"))
    if bid >= ask or max(price, ask) / min(price, bid) > 1.005:
        raise ValueError("Crossed or inconsistent Coinbase ticker")
    return price, source


def reference(client: httpx.Client, symbol: str, start: int) -> dict:
    """Approximate P(final TWAP >= opening TWAP) before the last minute starts."""
    if type(symbol) is not str or symbol not in ("BTC", "ETH", "SOL", "XRP"):
        raise ValueError("Unsupported Coinbase symbol")
    began = _now()
    if type(start) is not int or start % 300 or not 0 <= began - start * 1000 <= 240_000:
        raise ValueError("Need a current five-minute window with at least 60 seconds left")
    url = f"https://api.exchange.coinbase.com/products/{symbol}-USD"
    params = {"start": start - 61 * 60, "end": start - 1, "granularity": 60}
    rows, candles_ms = _get(client, url + "/candles", params)
    anchor, raw_sigma = _history(rows, start)
    ticker, received = _get(client, url + "/ticker")
    spot, source = _ticker(ticker)
    if not began <= candles_ms <= received <= (start + 240) * 1000:
        raise ValueError("Clock changed or the final averaging minute has begun")
    if source < start * 1000 or not 0 <= received - source <= _MAX_AGE_MS:
        raise ValueError("Stale or future Coinbase trade")

    # Linearize the arithmetic TWAP in log space. For driftless Brownian returns
    # the final minute adds 1/3 minute of variance, on top of the lead time.
    minutes = ((start + 240) * 1000 - source) / 60_000 + 1 / 3
    sigma = max(raw_sigma, _SIGMA_FLOOR)
    sd = math.hypot(sigma * math.sqrt(minutes), _PROXY_SD)
    return {
        "up": statistics.NormalDist().cdf((math.log(spot) - math.log(anchor)) / sd),
        "spot": spot,
        "anchor": anchor,
        "sigma": sigma,
        "source_ms": source,
        "received_ms": received,
        "candles_ms": candles_ms,
        "raw_sigma": raw_sigma,
        "effective_minutes": minutes,
        "proxy_sd": _PROXY_SD,
        "forecast_sd": sd,
        "product": symbol + "-USD",
        "start": start,
    }
