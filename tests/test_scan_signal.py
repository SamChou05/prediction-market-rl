"""Offline checks for the five-minute Coinbase price proxy."""

import json
import math
from datetime import UTC, datetime

import httpx
import pytest

from pmrl import scan_signal

START = 1_800_000_000
NOW = (START + 120) * 1000


def _iso(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat().replace("+00:00", "Z")


def _candles():
    # Sixty alternating close returns, with a last close of 100 and OHLC4 of 101.
    return [[START - i * 60, 98, 104, 102, 100 if i % 2 else 100.1, 8] for i in range(1, 62)]


@pytest.fixture
def run(monkeypatch):
    def probe(symbol="BTC", start=START, candles=None, changes=None, times=(NOW, NOW, NOW)):
        clock = iter(times)
        monkeypatch.setattr(scan_signal, "_now", lambda: next(clock))
        tick = {"time": _iso(NOW - 1250), "price": "101.1", "bid": "101.09", "ask": "101.11"}
        url = f"https://api.exchange.coinbase.com/products/{symbol}-USD"
        calls = []

        def exchange(request):
            assert request.method == "GET" and not request.content
            assert not {"authorization", "cookie", "x-private"}.intersection(request.headers)
            calls.append(str(request.url))
            if len(calls) == 1:
                assert calls[0].split("?")[0] == url + "/candles"
                assert dict(request.url.params) == {
                    "start": str(START - 3660),
                    "end": str(START - 1),
                    "granularity": "60",
                }
                return httpx.Response(200, json=_candles() if candles is None else candles)
            assert calls[1] == url + "/ticker"
            return httpx.Response(200, json=tick | (changes or {}))

        with httpx.Client(
            transport=httpx.MockTransport(exchange),
            auth=("unused", "unused"),
            params={"private": "unused"},
            cookies={"private": "unused"},
            headers={"x-private": "unused"},
        ) as client:
            result = scan_signal.reference(client, symbol, start)
        assert len(calls) == 2
        return result

    return probe


@pytest.mark.parametrize("symbol", ["BTC", "ETH", "SOL", "XRP"])
def test_last_trade_clock_closed_ohlc4_and_brownian_average(run, symbol):
    r = run(symbol)
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    assert r["product"] == symbol + "-USD" and r["start"] == START
    assert r["source_ms"] == NOW - 1250 and r["received_ms"] == r["candles_ms"] == NOW
    assert r["anchor"] == 101 and r["spot"] == 101.1
    sigma = math.log(1.001) * math.sqrt(60 / 59)
    assert r["sigma"] == pytest.approx(sigma)
    # The final minute contributes a third of a minute of variance.
    effective = (120 + 1.25 + 20) / 60
    sd = math.sqrt(sigma**2 * effective + 0.0002**2)
    assert r["forecast_sd"] == pytest.approx(sd)
    expected = 0.5 + 0.5 * math.erf(math.log(101.1 / 101) / (sd * math.sqrt(2)))
    assert r["up"] == pytest.approx(expected)


def test_earlier_and_post_start_candles_cannot_change_estimate(run):
    extras = [[START + offset, 1, 500, 500, 2, 1] for offset in (-3720, 0, 60, 120, 300)]
    assert run(candles=extras + _candles()[::-1]) == run()


def test_flat_price_floor_at_final_admissible_instant(run):
    deadline = (START + 240) * 1000
    flat = [[bar[0], 100, 100, 100, 100, 1] for bar in _candles()]
    tick = {"time": _iso(deadline), "price": 100, "bid": 99.99, "ask": 100.01}
    r = run(candles=flat, changes=tick, times=(deadline,) * 3)
    assert r["raw_sigma"] == 0 and r["sigma"] == 0.0002
    assert r["effective_minutes"] == pytest.approx(1 / 3)
    assert r["up"] == 0.5


@pytest.mark.parametrize(
    "symbol, start",
    [
        ("btc", START),
        ("../", START),
        ("BTC", START + 1),
        ("BTC", START - 300),
        ("BTC", START + 300),
        ("BTC", START * 1000),
        ("BTC", float(START)),
    ],
)
def test_invalid_window_or_symbol_makes_no_request(monkeypatch, symbol, start):
    monkeypatch.setattr(scan_signal, "_now", lambda: NOW)
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected GET"))) as c:
        with pytest.raises(ValueError):
            scan_signal.reference(c, symbol, start)


@pytest.mark.parametrize("missing", [0, 12, 60])
def test_missing_minute_cannot_be_replaced_by_earlier_or_later_data(run, missing):
    rows = _candles()
    rows.pop(missing)
    rows.extend([[START - 3720, 99, 102, 100, 100, 1], [START, 99, 102, 100, 100, 1]])
    with pytest.raises(ValueError, match="contiguous"):
        run(candles=rows)


@pytest.mark.parametrize(
    "row",
    [
        [START - 60, 98, 104, 102, 100, 8],  # Duplicate timestamp
        [START - 120, 98, 104, 102, 100],  # Missing volume
        [START - 61, 98, 104, 102, 100, 8],  # Misaligned bucket
        [START - 120, 103, 104, 102, 100, 8],  # Open below low
        [START - 120, 98, 104, 102, "nan", 8],
        [START - 120, 98, 104, 102, 100, 0],
    ],
)
def test_invalid_bar_rejected(run, row):
    candles = _candles()
    candles[1] = row
    with pytest.raises(ValueError):
        run(candles=candles)


@pytest.mark.parametrize(
    "change",
    [
        {"price": True},
        {"price": "NaN"},
        {"price": 0},
        {"price": 120},
        {"bid": "101.11"},
        {"ask": "105"},
        {"bid": None},
        {"time": None},
        {"time": "2027-01-01T00:00:00"},
        {"time": _iso(NOW - 10001)},
        {"time": _iso(NOW + 1)},
    ],
)
def test_bad_or_stale_trade_or_book(run, change):
    with pytest.raises(ValueError):
        run(changes=change)


def test_clock_boundaries(run):
    assert run(changes={"time": _iso(NOW - 10000)})["source_ms"] == NOW - 10000
    with pytest.raises(ValueError, match="Stale"):
        run(changes={"time": _iso(START * 1000 - 1)}, times=(START * 1000,) * 3)
    with pytest.raises(ValueError, match="Clock"):
        run(times=(NOW, NOW - 1, NOW))
    with pytest.raises(ValueError, match="final averaging"):
        run(times=(NOW, NOW, (START + 240) * 1000 + 1))


def test_do_not_follow_redirects(monkeypatch):
    monkeypatch.setattr(scan_signal, "_now", lambda: NOW)

    def redirect(request):
        assert request.url.host == "api.exchange.coinbase.com"
        return httpx.Response(302, headers={"Location": "https://other.invalid/"})

    with httpx.Client(transport=httpx.MockTransport(redirect), follow_redirects=True) as c:
        with pytest.raises(httpx.HTTPStatusError):
            scan_signal.reference(c, "XRP", START)


@pytest.mark.parametrize("payload", [b"NOT JSON", b" " * (256 * 1024) + b"[]"])
def test_invalid_or_oversized_exchange_response(monkeypatch, payload):
    monkeypatch.setattr(scan_signal, "_now", lambda: NOW)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=payload))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(ValueError, match="Coinbase response"):
            scan_signal.reference(client, "ETH", START)
