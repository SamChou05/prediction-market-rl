import json
from dataclasses import asdict

import httpx
import pytest

from pmrl.public import BOOK, MARKETS, discover, parse_book, poll, record

TIME = 1_750_000_000_000
RAW = {
    "asset_id": "123",
    "timestamp": str(TIME),
    "bids": [{"price": "0.10", "size": "3"}, {"price": "0.55", "size": "5"}],
    "asks": [{"price": "0.61", "size": "2"}, {"price": "0.60", "size": "7"}],
    "tick_size": "0.01",
}


def test_discover_maps_yes_by_name():
    market = {
        "id": "4",
        "active": True,
        "closed": False,
        "enableOrderBook": True,
        "acceptingOrders": True,
        "question": "Test?",
        "outcomes": '["No","Yes"]',
        "clobTokenIds": ["89", "91"],
    }

    def request(req):
        assert req.method == "GET" and str(req.url).split("?")[0] == MARKETS
        assert "Authorization" not in req.headers
        return httpx.Response(
            200,
            json=[
                {**market, "closed": True},
                {**market, "enableOrderBook": False},
                {**market, "outcomes": ["up", "down"]},
                {**market, "outcomes": "bad"},
                {**market, "clobTokenIds": ["1"]},
                market,
            ],
        )

    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        [contract] = discover(client)
        assert contract.token_id == "91"
        assert contract.question == "Test?"


def test_parse_unordered():
    book = parse_book(RAW, "123", TIME + 10)
    assert (book.bid, book.bid_size, book.ask, book.ask_size) == (0.55, 5, 0.6, 7)
    assert book.source_ms == TIME and book.timestamp_ms == TIME + 10


@pytest.mark.parametrize(
    "bad",
    [
        {"asset_id": "456"},
        {"bids": []},
        {"asks": [{"price": "0.01", "size": 2}]},
        {"bids": [{"price": "nan", "size": 3}]},
        {"tick_size": "0"},
        {"timestamp": str(TIME + 100)},
        {"timestamp": 1_750_000_000},
        {"asks": [{"price": "0.69", "size": "-4"}]},
        {"asks": ["bad"]},
    ],
)
def test_reject_bad_data(bad):
    with pytest.raises(ValueError):
        parse_book({**RAW, **bad}, "123", TIME)


def test_poll_and_record(monkeypatch, tmp_path):
    requests, errors, delays = [], [], []
    monkeypatch.setattr("pmrl.public.time.sleep", delays.append)

    def request(req):
        assert req.method == "GET" and str(req.url) == BOOK + "?token_id=123"
        assert "Authorization" not in req.headers
        requests.append(req)
        return httpx.Response(503 if len(requests) == 1 else 200, json=RAW)

    path = tmp_path / "demo" / "out.jsonl"
    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        books = list(record(poll(client, "123", count=3, interval=1, on_error=errors.append), path))
        assert [json.loads(line) for line in path.read_text().splitlines()] == [
            asdict(book) for book in books
        ]
        assert delays == [2, 1] and len(books) == 2 and len(errors) == 1
        with pytest.raises(FileExistsError):
            list(record(iter(books), path))
        assert list(poll(client, "123", count=2, deadline=0)) == []
        with pytest.raises(ValueError):
            list(poll(client, "bad", count=1))
        assert len(requests) == 3


def test_no_retries_for_denied_access():
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(403))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            list(poll(client, "123", count=2))


def test_skipped_sample_cancels_quotes_after_recording(tmp_path, monkeypatch):
    from pmrl.agents import baseline
    from pmrl.replay import read_books, replay
    from pmrl.spec import MarketConfig

    # The later ask would cross the earlier bid if the missing row were silently ignored.
    lower = {
        **RAW,
        "timestamp": str(TIME + 10_000),
        "bids": [{"price": "0.40", "size": "7"}],
        "asks": [{"price": "0.45", "size": "7"}],
    }
    data = iter([RAW, {**RAW, "asks": []}, lower])
    times = iter([(TIME + x) * 1_000_000 for x in (100, 5100, 10100)])
    monkeypatch.setattr("pmrl.public.time.sleep", lambda _: None)
    monkeypatch.setattr("pmrl.public.time.time_ns", lambda: next(times))
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=next(data)))
    ) as c:
        path = tmp_path / "demo.jsonl"
        books = list(record(poll(c, "123", count=3), path))
    assert len(books) == 2 and books[1].gap_before
    result = replay(read_books(path), baseline("fixed"), MarketConfig())
    assert result["gaps"] == 1 and result["fills"] == 0
