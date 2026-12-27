"""Synthetic Gamma and CLOB responses for the paper desk. No live requests."""

import json
from decimal import Decimal

import httpx
import pytest

from pmrl import desk_feed
from pmrl.desk_feed import discover_markets, fetch_book

CONDITION = "0x" + "ab" * 32
MARKET = {
    "id": "41",
    "slug": "blue-vs-gold",
    "question": "Which team wins?",
    "description": "  Gold must win in regulation.  ",
    "conditionId": CONDITION,
    "outcomes": '["Gold","Blue"]',
    "clobTokenIds": '["222","111"]',
    "active": True,
    "closed": False,
    "enableOrderBook": True,
    "acceptingOrders": True,
    "volume24hr": "123.45",
    "feesEnabled": True,
    "feeSchedule": {"exponent": 1, "rate": 0.05, "takerOnly": True},
    "orderMinSize": "5",
    "endDate": "2027-03-01T00:00:00Z",
    "events": [{"slug": "team-event"}],
}
SUMMARY = {
    "id": "41",
    "slug": "blue-vs-gold",
    "question": "Which team wins?",
    "rules": "Gold must win in regulation.",
    "condition_id": CONDITION,
    "outcomes": ["Gold", "Blue"],
    "tokens": ["222", "111"],
    "url": "https://polymarket.com/event/team-event",
    "volume": 123.45,
    "fee_rate": 0.05,
    "min_size": 5.0,
    "end_date": MARKET["endDate"],
}
OTHER = {**MARKET, "id": 59, "slug": "other-winner", "volume24hr": 302}
BOOK = {
    "market": CONDITION,
    "asset_id": "111",
    "timestamp": "1800000000025",
    "min_order_size": "2.5",
    "tick_size": "0.001",
    "bids": [
        {"price": "0.10", "size": "0.1"},
        {"price": "0.414", "size": "5"},
        {"price": 0.1, "size": 0.2},
    ],
    "asks": [{"price": "0.90", "size": "8"}, {"price": "0.426", "size": "12.5"}],
}


def _client(payload):
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))


def test_public_get_omits_client_credentials_and_ranks_active_binary_rows():
    def request(req):
        assert req.method == "GET" and req.url.host == "gamma-api.polymarket.com"
        assert req.url.path == "/markets"
        assert req.url.params["order"] == "volume24hr"
        assert req.url.params["ascending"] == "false"
        assert "authorization" not in req.headers and "cookie" not in req.headers
        assert "private" not in req.url.params
        rows = [MARKET, MARKET, OTHER, {**OTHER, "id": 60, "volume24hr": 1}]
        return httpx.Response(200, json=rows)

    with httpx.Client(
        transport=httpx.MockTransport(request),
        headers={"Authorization": "test-only"},
        cookies={"test": "unused"},
        params={"private": "unused"},
    ) as client:
        rows = discover_markets(client, limit=2)
    assert [row["id"] for row in rows] == ["59", "41"]
    assert rows[1] == SUMMARY


@pytest.mark.parametrize(
    "bad",
    [
        {"active": False},
        {"closed": True},
        {"archived": True},
        {"acceptingOrders": False},
        {"enableOrderBook": False},
        {"id": "12/3"},
        {"slug": "../slug"},
        {"conditionId": "short"},
        {"outcomes": "bad"},
        {"outcomes": ["Up", "up"]},
        {"outcomes": ["A", "B", "C"]},
        {"clobTokenIds": ["11", "11"]},
        {"clobTokenIds": ["8", "0"]},
        {"orderMinSize": 0},
        {"volume24hr": "inf"},
    ],
)
def test_bad_list_rows_are_skipped_and_exact_selection_rejected(bad):
    with _client([{**MARKET, **bad}]) as client:
        assert discover_markets(client) == []
    with _client({**MARKET, **bad}) as client, pytest.raises(ValueError):
        discover_markets(client, query="41")


@pytest.mark.parametrize(
    ("fields", "rate"),
    [
        ({"feesEnabled": False}, 0.0),
        ({"feeSchedule": None, "takerBaseFee": 1000}, None),
        ({"feeSchedule": {"takerOnly": True, "rate": 0.02}}, None),
        ({"feeSchedule": {"takerOnly": False, "rate": 0.02, "exponent": 1}}, None),
        ({"feeSchedule": {"takerOnly": True, "rate": "0.02", "exponent": 1}}, 0.02),
        ({"feeSchedule": {"takerOnly": True, "rate": 0.02, "exponent": 2}}, None),
        ({"feeSchedule": {"takerOnly": True, "rate": "NaN", "exponent": 1}}, None),
        ({"feeSchedule": {"takerOnly": True, "rate": 1.01, "exponent": 1}}, None),
    ],
)
def test_only_supported_fee_schedules_produce_a_rate(fields, rate):
    with _client({**MARKET, **fields}) as client:
        [row] = discover_markets(client, query="41")
    assert row["fee_rate"] == rate
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize(
    ("query", "expected_path"),
    [("41", "/markets/41"), ("blue-vs-gold", "/markets/slug/blue-vs-gold")],
)
def test_direct_market_paths_verify_identity(query, expected_path):
    def request(req):
        assert req.url.host == "gamma-api.polymarket.com" and req.url.path == expected_path
        return httpx.Response(200, json=MARKET)

    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        assert discover_markets(client, query=query) == [SUMMARY]
    with _client(OTHER) as client, pytest.raises(ValueError, match="did not match"):
        discover_markets(client, query=query)


def test_event_url_parent_and_selected_child_only_send_validated_slug():
    def request(req):
        assert str(req.url) == "https://gamma-api.polymarket.com/events/slug/team-event"
        return httpx.Response(200, json={"slug": "team-event", "markets": [MARKET, OTHER]})

    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        rows = discover_markets(client, query=SUMMARY["url"] + "/?ref=ignored#ignored")
        assert [r["id"] for r in rows] == ["59", "41"]
        assert discover_markets(client, query=SUMMARY["url"] + "/blue-vs-gold") == [SUMMARY]
        with pytest.raises(ValueError, match="No active"):
            discover_markets(client, query=SUMMARY["url"] + "/no-such-outcome")


def test_event_slug_fallback_only_on_market_not_found():
    paths = []

    def handler(req):
        paths.append(req.url.path)
        if len(paths) == 1:
            return httpx.Response(404)
        return httpx.Response(200, json={"slug": "team-event", "markets": [MARKET]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert discover_markets(client, query="team-event") == [SUMMARY]
    assert paths == ["/markets/slug/team-event", "/events/slug/team-event"]


def test_keyword_results_only_return_market_fields_and_trusted_links():
    def request(req):
        assert req.url.path == "/public-search"
        assert req.url.params["q"] == "gold & blue"
        assert req.url.params["search_profiles"] == req.url.params["search_tags"] == "false"
        return httpx.Response(
            200,
            json={
                "events": [
                    {"slug": "team-event", "markets": [{**MARKET, "events": []}]},
                    {"slug": "https://untrusted.example", "markets": [OTHER]},
                ],
                "profiles": [{"name": "ignored"}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        rows = discover_markets(client, query="gold & blue")
    assert rows[0]["url"] == "" and rows[1] == SUMMARY
    assert "profiles" not in json.dumps(rows)


@pytest.mark.parametrize(
    "query",
    [
        "http://polymarket.com/event/event-name",
        "https://polymarket.com.example/event/team-event",
        "https://polymarket.com@untrusted.example/event/team-event",
        "https://polymarket.com/event/../anything",
        "https://polymarket.com/event/bad%2Fslug",
        "//untrusted.example/event/team-event",
    ],
)
def test_nonofficial_or_ambiguous_links_never_make_requests(query):
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected GET"))) as c:
        with pytest.raises(ValueError):
            discover_markets(c, query=query)


def test_redirects_and_oversize_responses_fail_closed(monkeypatch):
    def request(req):
        assert req.url.host == "gamma-api.polymarket.com"
        return httpx.Response(302, headers={"Location": "https://untrusted.example"})

    with httpx.Client(transport=httpx.MockTransport(request), follow_redirects=True) as c:
        with pytest.raises(httpx.HTTPStatusError):
            discover_markets(c, query="41")
    with _client(MARKET) as c:
        data, _ = desk_feed._get(
            c, "https://gamma-api.polymarket.com/markets/41", parse_float=Decimal
        )
        assert data["feeSchedule"]["rate"] == Decimal("0.05")
        monkeypatch.setattr(desk_feed, "_MAX_BYTES", 10)
        with pytest.raises(ValueError, match="too large"):
            discover_markets(c, query="41")


def test_full_depth_uses_selected_outcome_aggregates_sizes_and_retains_both_times(monkeypatch):
    def request(req):
        assert (
            req.method == "GET" and str(req.url) == "https://clob.polymarket.com/book?token_id=111"
        )
        return httpx.Response(200, json=BOOK)

    monkeypatch.setattr(desk_feed.time, "time_ns", lambda: 1800000000000 * 1_000_000)
    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        row = fetch_book(client, SUMMARY, 1)
    assert row == {
        "bids": [[0.414, 5.0], [0.1, 0.3]],
        "asks": [[0.426, 12.5], [0.9, 8.0]],
        "tick": 0.001,
        "min_size": 2.5,
        "token_id": "111",
        "source_ms": 1800000000025,
        "received_ms": 1800000000000,
    }
    assert row == json.loads(json.dumps(row, allow_nan=False))


@pytest.mark.parametrize("side", ["bids", "asks"])
def test_one_sided_book(side):
    with _client({**BOOK, side: []}) as client:
        assert fetch_book(client, SUMMARY, 1)[side] == []


@pytest.mark.parametrize(
    "bad",
    [
        {"asset_id": "222"},
        {"market": "0x" + "00" * 32},
        {"timestamp": 1800000000},
        {"tick_size": 0},
        {"min_order_size": "inf"},
        {"asks": None},
        {"asks": [{"price": 0.414, "size": 1}]},
        {"asks": [{"price": 0.1, "size": 1}]},
        {"bids": [{"price": "0.3821", "size": 1}]},
        {"asks": [{"price": 0, "size": 1}]},
        {"bids": [{"price": 1, "size": 1}]},
        {"asks": [{"price": 0.7, "size": "NaN"}]},
        {"bids": [{"price": 0.2, "size": 0}]},
        {"bids": [{"price": 0.3, "size": True}]},
    ],
)
def test_invalid_book_payload_is_rejected(bad):
    with _client({**BOOK, **bad}) as client, pytest.raises(ValueError):
        fetch_book(client, SUMMARY, 1)


@pytest.mark.parametrize("index", [-1, 2, True, 0.5])
def test_bad_outcome_index_never_requests_a_book(index):
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected GET"))) as c:
        with pytest.raises(ValueError):
            fetch_book(c, SUMMARY, index)
