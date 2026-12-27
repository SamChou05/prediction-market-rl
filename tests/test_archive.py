import hashlib
import json
from collections import Counter

import httpx
import pytest

from pmrl import archive
from pmrl.replay import read_books

START = 1_767_225_600_000
SLUG = "btc-updown-5m-1767225600"
REF = {
    "market_id": "10",
    "event_id": "11",
    "token_id": "12",
    "session_start_ms": START,
    "session_end_ms": START + 300_000,
    "settlement": 1,
}


def row(second, **updates):
    return {
        "market_slug": SLUG,
        "coin": "btc",
        "contract_length": "5m",
        "token_id": "12",
        "capture_us": (START + second * 1000) * 1000,
        "end_us": (START + 300_000) * 1000,
        "seconds_to_close": 300 - second,
        "bid_prices": [0.4, 0.3],
        "bid_sizes": [4.2, 12],
        "ask_prices": [0.6],
        "ask_sizes": [5.6],
        "best_bid": 0.4,
        "best_ask": 0.6,
        "crossed": False,
        **updates,
    }


def test_session_window_gaps_and_offsets(tmp_path):
    rows = [
        row(-1),
        row(4),
        row(5),
        row(9),
        row(10),
        row(11, crossed=True),
        row(12),
        row(13, ask_prices=[]),
        row(298),
        row(299),
        row(300),
    ]
    tapes, counts = archive._convert(tmp_path, rows, {SLUG: REF})
    assert counts == {
        "up_rows": 11,
        "before_open": 1,
        "at_or_after_close": 1,
        "gaps": 1,
        "locked_or_crossed": 1,
        "missing_side": 1,
        "singletons": 1,
        "written_rows": 6,
        "markets_with_tapes": 1,
        "segments": 3,
    }
    assert [t["offset_steps"] for t in tapes] == [4, 9, 298]
    for tape in tapes:
        assert tape["market_id"] == "10" and tape["event_id"] == "11"
        assert tape["underlying"] == "btc" and "settlement" not in tape
        first, last = read_books(tmp_path / tape["path"])
        assert first.timestamp_ms == START + 1000 * tape["offset_steps"] == tape["start_ms"]
        assert last.timestamp_ms == first.timestamp_ms + 1000 == tape["end_ms"]
        assert first.source_ms is None
        assert (first.bid_size, first.ask_size) == (4.2, 5.6)


@pytest.mark.parametrize(
    "updates",
    [
        {"best_bid": 0.2},
        {"ask_prices": [0.4], "best_ask": 0.4},
        {"ask_prices": [0.3], "best_ask": 0.3},
        {"ask_prices": [0.6001], "best_ask": 0.6001},
        {"bid_prices": [0.4, 0.4]},
        {"bid_prices": [0.4, 0.5]},
        {"bid_sizes": [1]},
        {"bid_sizes": [1, -1]},
        {"ask_sizes": [float("nan")]},
        {"ask_sizes": [float("inf")]},
        {"capture_us": None},
        {"capture_us": START * 1000 + 50},
        {"seconds_to_close": 200},
    ],
)
def test_invalid_rows_cut_continuity_even_with_adjacent_seconds(updates):
    rows = [row(0), row(1, **updates), row(1), row(2)]
    counts = Counter()
    segments = list(archive._segments(rows, REF, counts))
    assert len(segments) == 2 and len(segments[0]) == 1
    assert counts["invalid_time"] + counts["invalid_book"] == 1


def test_reversals_duplicates_and_grid_changes():
    rows = [
        row(1),
        row(2),
        row(2),
        row(3),
        row(0),
        row(4),
        row(5, bid_prices=[0.4, 0.399]),
        row(6, bid_prices=[0.4, 0.391]),
    ]
    counts = Counter()
    segments = list(archive._segments(rows, REF, counts))
    assert [len(segment) for segment in segments] == [2, 1, 1, 2]
    assert segments[-1][0].tick_size == 0.001
    assert counts["tick_changes"] == 1 and counts["non_increasing"] == 2


@pytest.mark.parametrize(
    "updates",
    [{"coin": "eth"}, {"contract_length": "4h"}, {"token_id": "other"}, {"end_us": 0}],
)
def test_market_mismatch_fails_closed(updates):
    with pytest.raises(ValueError, match="identity"):
        list(archive._segments([row(0, **updates)], REF, Counter()))


def test_bounded_verified_download(tmp_path, monkeypatch):
    data = b"test"
    monkeypatch.setattr(archive, "SIZE", len(data))
    monkeypatch.setattr(archive, "SHA256", hashlib.sha256(data).hexdigest())
    path = tmp_path / "book.parquet"
    with pytest.raises(FileNotFoundError):
        archive._cache(path, offline=True)

    responses = iter([b"oversize", b"bad!", data])

    def request(req):
        assert req.method == "GET" and str(req.url) == archive.URL
        return httpx.Response(200, stream=httpx.ByteStream(next(responses)))

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(request))
    )
    for reason in ("byte limit", "SHA-256"):
        with pytest.raises(ValueError, match=reason):
            archive._cache(path, offline=False)
        assert not path.exists()
    archive._cache(path, offline=False)
    assert path.read_bytes() == data
    path.write_bytes(b"oops")
    with pytest.raises(ValueError, match="SHA-256"):
        archive._cache(path, offline=True)


def test_gamma_resolution_checks():
    market = {
        "slug": SLUG,
        "id": "10",
        "events": [{"id": "11"}],
        "clobTokenIds": '["12","13"]',
        "outcomes": '["Up","Down"]',
        "closed": True,
        "umaResolutionStatus": "resolved",
        "outcomePrices": '["1","0"]',
        "eventStartTime": "2026-01-01T00:00:00Z",
        "endDate": "2026-01-01T00:05:00Z",
    }
    assert archive._reference(market) == REF
    for bad in (
        {"closed": False},
        {"outcomePrices": '["0.5","0.5"]'},
        {"outcomes": '["Down","Up"]'},
    ):
        with pytest.raises(ValueError, match="ambiguous"):
            archive._reference({**market, **bad})


def test_local_parquet_reader_and_manifest_isolation(tmp_path, monkeypatch):
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "raw" / archive.FILENAME
    path.parent.mkdir()
    # Deliberately opposite winner labels. Only the verified reference may supply settlement.
    with duckdb.connect(":memory:") as db:
        db.execute(
            """
            COPY (
                SELECT 'btc-updown-5m-1767225600' market_slug, 'btc' coin, '5m' contract_length,
                    leg AS outcome, token AS token_id, 'no' winner, false is_winning_outcome,
                    to_timestamp(1767225900) market_end_at, to_timestamp(1767225600+i) captured_at,
                    300-i seconds_to_close, [0.4::DOUBLE] bid_prices, [1.5::DOUBLE] bid_sizes,
                    [0.6::DOUBLE] ask_prices, [2.5::DOUBLE] ask_sizes,
                    0.4::DOUBLE best_bid, 0.6::DOUBLE best_ask, false crossed
                FROM range(5,8) t(i), (VALUES ('Up','12'),('Down','13')) AS u(leg,token)
                ORDER BY i
            ) TO ? (FORMAT parquet)
            """,
            [str(path)],
        )
    monkeypatch.setattr(archive, "SIZE", path.stat().st_size)
    monkeypatch.setattr(archive, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    markets = {SLUG: REF}
    ref = json.dumps(markets, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setattr(archive, "REFERENCE_SHA256", hashlib.sha256(ref).hexdigest())
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("network used"))
    manifest_path = tmp_path / "manifest.json"
    with pytest.raises(FileNotFoundError):
        archive.prepare(tmp_path, offline=True)
    manifest_path.write_text(json.dumps({"markets": {SLUG: {**REF, "settlement": 0}}}))
    with pytest.raises(ValueError, match="pinned reference"):
        archive.prepare(tmp_path, offline=True)
    manifest_path.unlink()
    with monkeypatch.context() as patch:
        patch.setattr(archive, "_markets", lambda *args: markets)
        result = archive.prepare(tmp_path, offline=True)
    assert archive.prepare(tmp_path, offline=True) == result
    assert result["markets"][SLUG]["settlement"] == 1
    [tape] = result["tapes"]
    assert tape["rows"] == 3 and tape["offset_steps"] == 5
    assert "settlement" not in tape
    assert [book.token_id for book in read_books(tmp_path / tape["path"])] == ["12"] * 3
