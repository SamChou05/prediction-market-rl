import hashlib
import json
from dataclasses import asdict

import httpx
import pytest

from pmrl import history
from pmrl.agents import baseline
from pmrl.replay import read_books, replay
from pmrl.spec import BookSnapshot, MarketConfig


def row(second=0, **updates):
    # Synthetic fixture with deliberately unsorted ladders.
    return json.dumps(
        {
            "market_id": "10",
            "outcome": "Yes",
            "token_id": "123",
            "timestamp": f"2026-01-01T00:00:{second:02}Z",
            "bids": [{"price": 0.1, "size": 10}, {"price": 0.4, "size": 1.25}],
            "asks": [{"price": 0.8, "size": 20}, {"price": 0.6, "size": 3.5}],
            "best_bid": 0.4,
            "best_ask": 0.6,
            "resolved_winner": "No",
            **updates,
        }
    ).encode()


def test_interleaved_markets_legs_and_no_lookahead():
    rows = [
        row(),
        row(market_id="11", token_id="456"),
        row(outcome="No", token_id="789"),
        row(1),
        row(1, outcome="No", token_id="789"),
    ]
    tapes, counts = history.split_books(rows)
    assert counts == {"rows": 5, "accepted": 5}
    assert tapes.keys() == {("10", "yes"), ("10", "no"), ("11", "yes")}
    assert [b.token_id for b in tapes["10", "no"][0]] == ["789", "789"]
    [books] = tapes["10", "yes"]
    assert books[0] == BookSnapshot(1767225600000, "123", 0.4, 0.6, 1.25, 3.5)
    changed, _ = history.split_books([row(resolved_winner="Yes", winner="Yes"), row(1)])
    assert changed["10", "yes"] == [books]


@pytest.mark.parametrize(
    "bad",
    [
        b"broken",
        b"null",
        row(1, bids=[]),
        row(1, asks=[]),
        row(1, asks=[{"price": 0.4, "size": 5}], best_ask=0.4),
        row(1, asks=[{"price": 0.3, "size": 5}], best_ask=0.3),
        row(1, best_ask=0.7),
        row(1, bids=[{"price": 0.4, "size": float("nan")}]),
        row(1, bids=[{"price": 0.4, "size": -1}]),
        row(1, bids=[{"price": 0.4, "size": 1}] * 2),
        row(1, token_id=123),
        row(1, token_id="0"),
        row(1, token_id=str(2**256)),
        row(1, market_id="../other"),
        row(1, timestamp="2026-01-01T00:00:01"),
        row(1, asks=[{"price": 0.605, "size": 5}], best_ask=0.605),
    ],
)
def test_invalid_row_cancels_even_with_adjacent_times(bad):
    tapes, counts = history.split_books([row(), bad, row(1)])
    assert [len(segment) for segment in tapes["10", "yes"]] == [1, 1]
    assert counts["invalid"] + counts["one_sided"] == 1


def test_gaps_duplicates_and_reversals():
    tapes, counts = history.split_books(map(row, [0, 1, 4, 5, 5, 6, 3, 7]))
    assert [len(segment) for segment in tapes["10", "yes"]] == [2, 2, 1, 1]
    assert counts == {"rows": 8, "accepted": 6, "gaps": 1, "non_increasing": 2}
    with pytest.raises(ValueError, match="conflicting token"):
        history.split_books([row(), row(1, token_id="456")])


def test_offline_prepare_and_replay(tmp_path, monkeypatch):
    def network_forbidden(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(httpx, "Client", network_forbidden)
    with pytest.raises(FileNotFoundError):
        history.prepare(tmp_path, offline=True)
    data = b"\n".join([row(), row(1), row(2, asks=[]), row(3)])
    monkeypatch.setattr(history, "SIZE", len(data))
    monkeypatch.setattr(history, "SHA256", hashlib.sha256(data).hexdigest())
    cache = tmp_path / "raw" / history.FILENAME
    cache.parent.mkdir()
    cache.write_bytes(data)
    manifest = history.prepare(tmp_path, offline=True)
    assert manifest == history.prepare(tmp_path, offline=True)
    assert manifest == json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["counts"] == {"rows": 4, "accepted": 3, "one_sided": 1}
    assert [tape["rows"] for tape in manifest["tapes"]] == [2, 1]
    path = tmp_path / "10-yes-001.jsonl"
    books = list(read_books(path))
    assert [json.loads(line) for line in path.read_bytes().splitlines()] == [
        {k: v for k, v in asdict(b).items() if k != "gap_before"} for b in books
    ]
    result = replay(books, baseline("idle"), MarketConfig())
    assert result["snapshots"] == 2 and result["settlement"] is None
    path.write_text("different")
    with pytest.raises(FileExistsError):
        history.prepare(tmp_path, offline=True)
    assert path.read_text() == "different"
    cache.write_bytes(data[:-1] + b"!")
    with pytest.raises(ValueError, match="SHA-256"):
        history.prepare(tmp_path, offline=True)


@pytest.mark.parametrize("data", [b"ok", b"no", b"o", b"too long"])
def test_download_verifies_before_writing(tmp_path, monkeypatch, data):
    def request(req):
        assert req.method == "GET" and str(req.url) == history.URL
        assert "Authorization" not in req.headers
        return httpx.Response(200, stream=httpx.ByteStream(data))

    client = httpx.Client(transport=httpx.MockTransport(request))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(history, "SIZE", 2)
    monkeypatch.setattr(history, "SHA256", hashlib.sha256(b"ok").hexdigest())
    path = tmp_path / "file"
    if data == b"ok":
        assert history.sample(path) == path.read_bytes() == b"ok"
    else:
        with pytest.raises(ValueError, match="byte limit|SHA-256"):
            history.sample(path)
        assert not path.exists()
