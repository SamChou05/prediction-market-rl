"""Offline checks of the five-minute contract and its two public identities."""

import json
from datetime import UTC, datetime

import httpx
import pytest

from pmrl.desk_feed import _market
from pmrl.scan_feed import _rules, current_market

START = 1_800_000_000
CONDITION = "0x" + "ab" * 32


def _records(symbol="BTC", name="Bitcoin", rate=0.05):
    slug = f"{symbol.lower()}-updown-5m-{START}"
    source = f"https://data.chain.link/streams/{symbol.lower()}-usd-twap-60s-streams"
    description = _rules(symbol, source).replace(". ", ".\n")
    title = f"{name} Up or Down - Example"
    begins = datetime.fromtimestamp(START, UTC).isoformat()
    common = {
        "slug": slug,
        "description": description,
        "resolutionSource": source,
        "endDate": datetime.fromtimestamp(START + 300, UTC).isoformat(),
        "active": True,
        "closed": False,
    }
    row = {
        **common,
        "id": "123",
        "question": title,
        "conditionId": CONDITION,
        "eventStartTime": begins,
        "outcomes": '["Up", "Down"]',
        "clobTokenIds": '["1234", "5678"]',
        "feesEnabled": True,
        "feeSchedule": {"exponent": 1, "rate": rate, "takerOnly": True},
        "orderMinSize": 5,
        "enableOrderBook": True,
        "acceptingOrders": True,
    }
    event = {**common, "title": title, "startTime": begins, "markets": [row]}
    clob = {
        "c": CONDITION,
        "ao": True,
        "mos": 5,
        "t": [{"t": "1234", "o": "Up"}, {"t": "5678", "o": "Down"}],
        "tbf": 1000,
        "fd": {"r": rate, "e": 1, "to": True},
    }
    return event, clob


def _run(event, clob, symbol="BTC"):
    urls = [
        f"https://gamma-api.polymarket.com/events/slug/{symbol.lower()}-updown-5m-{START}",
        f"https://clob.polymarket.com/clob-markets/{CONDITION}",
    ]
    requests = []

    def respond(req):
        assert req.method == "GET" and str(req.url) == urls[len(requests)]
        assert "authorization" not in req.headers and "cookie" not in req.headers
        requests.append(req)
        if len(requests) == 1:
            return httpx.Response(200, json=event)
        assert clob is not None, "A bad Gamma record must stop before the CLOB lookup"
        return httpx.Response(200, json=clob)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = current_market(client, symbol, START)
    assert len(requests) == 2
    return result


@pytest.mark.parametrize(
    ("symbol", "name", "rate"),
    [
        ("BTC", "Bitcoin", 0.05),
        ("ETH", "Ethereum", 0.01),
        ("SOL", "Solana", 0.01),
        ("XRP", "XRP", 0.01),
    ],
)
def test_exact_binary_desk_identity_and_market_specific_rates(symbol, name, rate):
    event, clob = _records(symbol, name, rate)
    result = _run(event, clob, symbol.lower())
    assert result == {
        **_market(event["markets"][0], event["slug"]),
        "symbol": symbol,
        "start": START,
    }
    assert result["fee_rate"] == rate
    assert f"{symbol}/USD" in result["rules"]
    assert "greater than or equal to the 60-second TWAP" in result["rules"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("greater than or equal to", "greater than"),
        ("greater than or equal to", "less than or equal to"),
        ("beginning", "end"),
        ("60-second", "30-second"),
        ("time-weighted average price", "spot price"),
        ("Chainlink", "Another source"),
        ("BTC/USD", "ETH/USD"),
        ("Bitcoin", "Solana"),
        ('"Down"', '"Up"'),
        ("btc-usd-twap-60s-streams", "btc-usd"),
    ],
)
def test_fail_closed_even_if_both_descriptions_change_together(old, new):
    event, _ = _records()
    for record in (event, event["markets"][0]):
        assert old in record["description"]
        record["description"] = record["description"].replace(old, new)
    with pytest.raises(ValueError, match="TWAP"):
        _run(event, None)


@pytest.mark.parametrize(
    ("where", "field", "value"),
    [
        ("event", "startTime", "2027-01-01T10:00:00Z"),
        ("event", "endDate", None),
        ("event", "closed", True),
        ("event", "slug", "btc-updown-15m-1800000000"),
        ("event", "description", "Spot price decides the winner"),
        ("event", "markets", []),
        ("event", "resolutionSource", "https://data.chain.link/streams/eth-usd-twap-60s-streams"),
        ("market", "eventStartTime", "2027-01-15T08:00:00"),
        ("market", "endDate", "2027-01-15T08:10:00Z"),
        ("market", "outcomes", ["Down", "Up"]),
        ("market", "clobTokenIds", ["1234", "1234"]),
        ("market", "conditionId", "invalid"),
        ("market", "resolutionSource", ""),
        ("market", "acceptingOrders", False),
        ("market", "feeSchedule", None),
        ("market", "feeSchedule", {"rate": 0.05, "takerOnly": True, "exponent": 2}),
        ("market", "feesEnabled", False),
    ],
)
def test_bad_gamma_record_stops_before_clob_lookup(where, field, value):
    event, _ = _records()
    record = event if where == "event" else event["markets"][0]
    record[field] = value
    with pytest.raises(ValueError):
        _run(event, None)


@pytest.mark.parametrize(
    "bad",
    [
        {"c": "0x" + "ee" * 32},
        {"t": [{"t": "5678", "o": "Up"}, {"t": "1234", "o": "Down"}]},
        {"t": [{"t": "1234", "o": "Down"}, {"t": "5678", "o": "Up"}]},
        {"t": [{"t": "1234", "o": "Up"}]},
        {"fd": None},
        {"fd": {"r": 0.06, "e": 1, "to": True}},
        {"fd": {"r": 0.05, "e": 1, "to": False}},
        {"fd": {"r": 0.05, "e": 2, "to": True}},
        {"mos": 6},
        {"ao": False},
    ],
)
def test_clob_identity_and_fee_must_agree(bad):
    event, clob = _records()
    with pytest.raises(ValueError, match="CLOB"):
        _run(event, {**clob, **bad})


def test_missing_clob_fee_requires_explicit_fee_free_gamma_market():
    event, clob = _records()
    del clob["fd"]
    with pytest.raises(ValueError, match="fee"):
        _run(event, clob)
    event["markets"][0].update(feesEnabled=False, feeSchedule=None)
    assert _run(event, clob)["fee_rate"] == 0.0


@pytest.mark.parametrize(
    ("symbol", "start"),
    [
        ("BTC/USDT", START),
        ("DOGE", START),
        ("ETH", START + 1),
        ("XRP", START * 1000),
        ("BTC", True),
    ],
)
def test_invalid_requests_stay_offline(symbol, start):
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: pytest.fail("unexpected GET"))
    ) as client:
        with pytest.raises(ValueError):
            current_market(client, symbol, start)
