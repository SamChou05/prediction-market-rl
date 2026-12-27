"""Open-position marks from invented saved entries and public HTTP fixtures."""

import json
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from pmrl import desk_feed, desk_mark
from pmrl.desk_mark import mark_open

NOW = 1_800_000_000_000
CONDITION = "0x" + "ab" * 32


@pytest.fixture
def desk(monkeypatch):
    saved = {
        "id": "81",
        "slug": "red-or-blue",
        "condition_id": CONDITION,
        "outcomes": ["Red", "Blue"],
        "tokens": ["101", "102"],
        "fee_rate": 0,
        "min_size": 1,
    }
    entry = {
        "market": saved,
        "index": 1,
        "book": {"token_id": "102"},
        "quote": {"shares": 5, "buy": {"cash": 2.65, "complete": True, "filled": 5}},
    }
    gamma = {
        "id": "81",
        "slug": "red-or-blue",
        "question": "Red or blue?",
        "active": True,
        "closed": False,
        "acceptingOrders": True,
        "enableOrderBook": True,
        "conditionId": CONDITION,
        "outcomes": ["Red", "Blue"],
        "clobTokenIds": ["101", "102"],
        "orderMinSize": 2,
        "feesEnabled": True,
        "feeSchedule": {"rate": 0.1, "takerOnly": True, "exponent": 1},
    }
    depth = {
        "market": CONDITION,
        "asset_id": "102",
        "timestamp": str(NOW - 250),
        "tick_size": "0.01",
        "min_order_size": "4",
        "bids": [{"price": "0.55", "size": "8"}, {"price": "0.60", "size": "2"}],
        "asks": [{"price": "0.65", "size": "1"}],
    }
    state = SimpleNamespace(entry=entry, gamma=gamma, depth=depth, requests=[], received=NOW)
    monkeypatch.setattr(desk_mark, "time", SimpleNamespace(time_ns=lambda: NOW * 1_000_000))
    monkeypatch.setattr(
        desk_feed, "time", SimpleNamespace(time_ns=lambda: state.received * 1_000_000)
    )

    def respond(request):
        assert request.method == "GET"
        state.requests.append(str(request.url))
        if len(state.requests) == 1:
            assert state.requests[0] == "https://gamma-api.polymarket.com/markets/81"
            return httpx.Response(200, json=gamma)
        assert state.requests[1] == "https://clob.polymarket.com/book?token_id=102"
        return httpx.Response(200, json=depth)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        state.client = client
        yield state


def test_full_sale_walks_bids_uses_current_fees_and_preserves_entry(desk):
    original = deepcopy(desk.entry)
    # Sell two at 60 cents, three at 55 cents and pay the fee at each level.
    net = 2 * 0.60 + 3 * 0.55 - 0.1 * (2 * 0.6 * 0.4 + 3 * 0.55 * 0.45)
    result = mark_open(desk.client, desk.entry)
    assert result == {
        "market_id": "81",
        "proceeds": pytest.approx(net),
        "pnl": pytest.approx(net - 2.65),
        "midpoint": 0.625,
        "book_ms": NOW - 250,
    }
    assert desk.entry == original
    assert result == json.loads(json.dumps(result, allow_nan=False))


def test_bid_only_mark_and_current_zero_fee(desk):
    desk.depth["asks"] = []
    desk.gamma["feesEnabled"] = False
    result = mark_open(desk.client, desk.entry)
    assert result["midpoint"] is None
    assert result["proceeds"] == 2.85


@pytest.mark.parametrize(
    "changed",
    [
        {"id": "82"},
        {"slug": "other-contract"},
        {"conditionId": "0x" + "11" * 32},
        {"outcomes": ["Blue", "Red"]},
        {"clobTokenIds": ["103", "102"]},
        {"closed": True},
        {"feeSchedule": None},
    ],
)
def test_unverifiable_contract_stops_before_book_lookup(desk, changed):
    desk.gamma.update(changed)
    with pytest.raises(ValueError):
        mark_open(desk.client, desk.entry)
    assert len(desk.requests) == 1


@pytest.mark.parametrize("case", ["token", "invalid_index", "partial", "unknown_cost", "missing"])
def test_saved_position_validation_precedes_network(desk, case):
    if case == "token":
        desk.entry["book"]["token_id"] = "101"
    elif case == "invalid_index":
        desk.entry["index"] = True
    elif case == "partial":
        desk.entry["quote"]["buy"]["filled"] = 4
    elif case == "unknown_cost":
        desk.entry["quote"]["buy"]["cash"] = float("nan")
    else:
        del desk.entry["quote"]
    with pytest.raises(ValueError):
        mark_open(desk.client, desk.entry)
    assert not desk.requests


@pytest.mark.parametrize("case", ["gamma_minimum", "book_minimum", "partial", "empty", "token"])
def test_no_mark_for_an_unavailable_full_sale(desk, case):
    if case == "gamma_minimum":
        desk.gamma["orderMinSize"] = 6
    elif case == "book_minimum":
        desk.depth["min_order_size"] = "6"
    elif case == "partial":
        desk.depth["bids"][0]["size"] = "2.99"
    elif case == "empty":
        desk.depth["bids"] = []
    else:
        desk.depth["asset_id"] = "101"
    with pytest.raises(ValueError):
        mark_open(desk.client, desk.entry)


@pytest.mark.parametrize(
    ("received_age", "source_age", "valid"),
    [
        (29_999, 59_999, True),
        (30_000, 30_000, False),
        (0, 60_000, False),
        (-1, 1, False),
        (0, -1000, True),
        (5_000, 3_999, False),  # Exchange was over one second ahead at receipt.
    ],
)
def test_receipt_and_source_clock_boundaries(desk, received_age, source_age, valid):
    desk.received = NOW - received_age
    desk.depth["timestamp"] = str(NOW - source_age)
    if valid:
        assert mark_open(desk.client, desk.entry)["book_ms"] == NOW - source_age
    else:
        with pytest.raises(ValueError, match="stale|clocks"):
            mark_open(desk.client, desk.entry)


def test_transport_failures_propagate(desk):
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            mark_open(client, desk.entry)
