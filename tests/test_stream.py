"""Offline market-channel tests with synthetic messages, clock and transport."""

import json
from collections import Counter
from dataclasses import asdict, replace
from datetime import UTC, datetime
from math import ceil

import httpx
import pytest

from pmrl import stream
from pmrl.flow import Trade

START = 1_800_000_000
T = START * 1000
CONDITION = "0x" + "a" * 64
UP = "1234"
DOWN = "5678"


def metadata():
    return {
        "slug": f"btc-updown-5m-{START}",
        "conditionId": CONDITION,
        "outcomes": json.dumps(["Down", "Up"]),
        "clobTokenIds": json.dumps([DOWN, UP]),
        "orderPriceMinTickSize": 0.01,
        "orderMinSize": 5,
        "eventStartTime": datetime.fromtimestamp(START, UTC).isoformat(),
        "endDate": datetime.fromtimestamp(START + 300, UTC).isoformat(),
        "active": True,
        "closed": False,
        "acceptingOrders": True,
        "enableOrderBook": True,
    }


MARKET = stream.parse_market(metadata(), START)


def event(kind, source=T, **values):
    return dict(event_type=kind, market=CONDITION, timestamp=str(source), asset_id=UP, **values)


def snapshot(seq=0, source=T, epoch="a"):
    return event(
        "book",
        source,
        epoch=epoch,
        seq=seq,
        bids=[{"price": "0.45", "size": "11"}, {"price": "0.49", "size": "9"}],
        asks=[{"price": "0.51", "size": "7"}, {"price": "0.57", "size": "4"}],
    )


def change(seq=1, price=0.49, size=12, epoch="a"):
    return dict(seq=seq, epoch=epoch, asset_id=UP, price=price, size=size, side="BUY")


def trade(source=T):
    return event(
        "last_trade_price",
        source,
        size="5.5",
        price="0.51",
        side="BUY",
        transaction_hash="unused",
        wallet="private",
        fee_rate_bps="0",
    )


def send(feed, payload, at=T):
    feed.receive(json.dumps(payload).encode(), at)


def test_contract_uses_actual_up_label_and_utc_boundaries():
    assert MARKET.token_id == UP and MARKET.end_ms == T + 300_000
    with pytest.raises(ValueError):
        stream.parse_market(metadata(), START + 1)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("slug", "btc-updown-15m-1800000000"),
        ("eventStartTime", "2027-01-15T08:00:00"),
        ("endDate", "2027-01-01T00:00:00Z"),
        ("conditionId", "invalid"),
        ("closed", True),
        ("active", 1),
        ("acceptingOrders", False),
        ("enableOrderBook", False),
        ("outcomes", ["No", "Yes"]),
        ("clobTokenIds", [UP, UP]),
        ("clobTokenIds", [UP, "-2"]),
        ("orderMinSize", float("nan")),
        ("orderPriceMinTickSize", 0.03),
    ],
)
def test_reject_unverified_contracts(key, bad):
    with pytest.raises(ValueError):
        stream.parse_market({**metadata(), key: bad}, START)


def test_up_only_absolute_levels_and_anonymous_prints_in_receipt_order():
    feed = stream._Feed(MARKET, Counter())
    send(feed, [snapshot()])
    changes = [
        change(size=0),
        {**change(), "asset_id": DOWN},
        change(2, 0.47, 8),
        {**change(3, 0.47, 2), "best_bid": "0.47", "best_ask": "0.51"},
    ]
    send(feed, event("price_change", T + 35, price_changes=changes), T + 25)
    send(
        feed,
        [
            trade(T + 100),
            {**trade(), "asset_id": DOWN},
            {**trade(T + 50), "side": "SELL", "price": "0.47"},
        ],
        T + 75,
    )
    frame = feed.close_frame(T + 80)
    assert frame.book.bid == 0.47 and frame.book.bid_size == 2
    assert frame.book.ask == 0.51 and frame.book.ask_size == 7
    assert frame.book.source_ms is None and frame.book.timestamp_ms == T + 80
    assert frame.book_received_ms == T + 25 and frame.book_source_ms == T + 35
    assert frame.trades == (
        Trade(T + 75, T + 100, 0.51, 5.5, "BUY"),
        Trade(T + 75, T + 50, 0.47, 5.5, "SELL"),
    )
    assert "private" not in json.dumps(asdict(frame))
    assert not frame.gap_before
    assert not feed.close_frame(T + 900).trades


def test_sequence_hole_requires_fresh_snapshot_and_blocks_matching():
    feed = stream._Feed(MARKET, Counter())
    send(feed, snapshot())
    send(feed, event("price_change", price_changes=[change(1)]))
    send(feed, snapshot(0))  # Old snapshots cannot undo an applied change.
    send(feed, event("price_change", price_changes=[change(1, size=19)]))
    assert feed.close_frame(T + 50).book.bid_size == 12
    send(feed, event("price_change", price_changes=[change(3)]), T + 51)
    send(feed, snapshot(2), T + 52)
    broken = feed.close_frame(T + 60)
    assert broken.gap_before and broken.book is None
    send(feed, snapshot(3), T + 61)
    resumed = feed.close_frame(T + 70)
    assert resumed.gap_before and resumed.book.gap_before
    assert not feed.close_frame(T + 80).gap_before
    assert feed.counts["sequence_gaps"] == 1


def test_epoch_restart_unnumbered_update_and_retired_publisher():
    feed = stream._Feed(MARKET, Counter())
    send(feed, snapshot(6))
    send(feed, event("price_change", price_changes=[change(7, epoch="b")]))
    send(feed, snapshot(7))
    assert feed.close_frame(T + 100).book is None
    send(feed, snapshot(7, epoch="b"), T + 101)
    assert feed.close_frame(T + 110).book
    send(feed, event("price_change", price_changes=[change(None, epoch=None)]), T + 111)
    assert feed.close_frame(T + 120).book is None
    assert feed.counts["epoch_changes"] == feed.counts["lost_sequence"] == 1


def test_initial_snapshot_tick_override_and_subsequent_change():
    feed = stream._Feed(MARKET, Counter())
    send(feed, {**snapshot(), "tick_size": "0.001"})
    assert feed.close_frame(T + 50).book.tick_size == 0.001
    send(feed, event("tick_size_change", new_tick_size="0.01"), T + 51)
    assert feed.close_frame(T + 60).book is None
    send(feed, snapshot(1), T + 61)
    recovered = feed.close_frame(T + 70)
    assert recovered.gap_before and recovered.book.tick_size == 0.01


def test_invalid_best_levels_stale_data_or_clock_jumps_cannot_create_a_quote():
    feed = stream._Feed(MARKET, Counter())
    send(feed, snapshot())
    send(feed, event("price_change", price_changes=[{**change(), "best_bid": "0.40"}]))
    assert feed.close_frame(T + 500).book is None
    send(feed, snapshot(1), T + 501)
    assert feed.close_frame(T + 2001).book is None
    send(feed, snapshot(2), T + 2100)
    assert feed.close_frame(T + 2200).book is None
    assert feed.counts["stale_events"] == feed.counts["stale_books"] == 1
    with pytest.raises(ValueError, match="receipt"):
        send(feed, snapshot(3), T + 2199)
    with pytest.raises(ValueError, match="ahead"):
        send(feed, snapshot(3, T + 4000), T + 2201)
    with pytest.raises(ValueError, match="outside"):
        feed.close_frame(MARKET.end_ms)


class _Clock:
    def __init__(self, ms=T):
        self.now = ms

    def time_ns(self):
        return self.now * 1_000_000

    def monotonic(self):
        return (self.now - T) / 1000

    def sleep(self, seconds):
        self.now += max(1, round(seconds * 1000))


class _Socket:
    def __init__(self, clock, *, pong=True):
        self.clock = clock
        self.sent = []
        self.pong = pong
        self.next_update = clock.now + 100
        self.seq = 0

    def send(self, message):
        self.sent.append(message)

    def recv(self, *, timeout, decode):
        assert decode is False
        if self.sent[-1] == "PING" and self.pong:
            self.pong = False
            return b"PONG"
        if self.next_update > self.clock.now + timeout * 1000:
            self.clock.now += max(1, ceil(timeout * 1000))
            raise TimeoutError
        self.clock.now = self.next_update
        self.next_update += 1000
        self.seq += 1
        return json.dumps([snapshot(self.seq, self.clock.now), trade(self.clock.now)]).encode()


def test_heartbeat_session_cutoff_and_size_limit(monkeypatch):
    clock = _Clock(MARKET.end_ms - 12_400)
    monkeypatch.setattr(stream, "time", clock)
    sock = _Socket(clock)
    stats = stream._stats(300)
    frames = []
    stream._collect(sock, MARKET, 300, frames.append, stats)
    assert json.loads(sock.sent[0]) == {"type": "market", "assets_ids": [UP]}
    assert sock.sent[1:] == ["PING"] and stats["counts"]["pongs"] == 1
    assert all(frame.timestamp_ms < MARKET.end_ms for frame in frames)
    assert stats["frames"] == stats["trades"] == stats["books"] == len(frames) == 12
    monkeypatch.setattr(stream, "MAX_BYTES", 1)
    with pytest.raises(ValueError, match="traffic"):
        stream._collect(_Socket(clock), MARKET, 1, frames.append, stream._stats(1))


def test_missing_heartbeat_fails_closed(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(stream, "time", clock)
    with pytest.raises(TimeoutError, match="heartbeat"):
        stream._collect(_Socket(clock, pong=False), MARKET, 20, lambda _: None, stream._stats(20))


def test_record_readback_and_disconnected_status(monkeypatch, tmp_path):
    clock = _Clock()
    monkeypatch.setattr(stream, "time", clock)

    def get(url, *, timeout):
        assert url == f"{stream.MARKETS}/slug/{MARKET.slug}"
        return httpx.Response(200, json=metadata(), request=httpx.Request("GET", url))

    def subscribe(market, seconds, emit, stats):
        stream._collect(_Socket(clock), market, seconds, emit, stats)

    monkeypatch.setattr(stream.httpx, "get", get)
    monkeypatch.setattr(stream, "_subscribe", subscribe)
    path = tmp_path / "one.jsonl"
    stats = stream.record(START, path, 3)
    assert json.loads(path.with_suffix(".metadata.json").read_text()) == stats
    assert stats["status"] == "complete" and stats["frames"] == 3
    rows = list(stream.read_frames(path))
    assert len(rows) == 3 and rows[0].trades[0].side == "BUY"
    assert "transaction_hash" not in path.read_text() and "wallet" not in path.read_text()
    with pytest.raises(FileExistsError):
        stream.record(START, path, 3)

    def disconnect(*args):
        raise ConnectionError("secret remote payload")

    monkeypatch.setattr(stream, "_subscribe", disconnect)
    broken = tmp_path / "broken.jsonl"
    with pytest.raises(ConnectionError):
        stream.record(START, broken, 2)
    diagnostic = broken.with_suffix(".metadata.json").read_text()
    assert "secret" not in diagnostic and json.loads(diagnostic)["status"] == "failed"


def test_reject_tampered_frame_chronology_and_token(tmp_path):
    feed = stream._Feed(MARKET, Counter())
    send(feed, snapshot())
    first = feed.close_frame(T + 100)
    send(feed, trade(T + 200), T + 200)
    second = feed.close_frame(T + 1100)
    path = tmp_path / "tape.jsonl"
    for bad in [
        first,
        replace(second, book=replace(second.book, token_id=DOWN)),
        replace(second, book_received_ms=T + 1200),
        replace(second, trades=(replace(second.trades[0], received_ms=T + 100),)),
        replace(second, trades=(replace(second.trades[0], size=0),)),
    ]:
        path.write_text(json.dumps(asdict(first)) + "\n" + json.dumps(asdict(bad)) + "\n")
        with pytest.raises(ValueError, match=":2:"):
            list(stream.read_frames(path))


def test_one_sided_near_expiry_retains_prints_without_inventing_a_book():
    feed = stream._Feed(MARKET, Counter())
    now = MARKET.end_ms - 1500
    send(feed, {**snapshot(1, now), "bids": []}, now)
    send(feed, trade(now + 20), now + 20)
    one_sided = feed.close_frame(now + 100)
    assert one_sided.book is None and one_sided.gap_before
    assert len(one_sided.trades) == 1
    assert feed.counts["one_sided_frames"] == 1
    send(feed, snapshot(2, now + 350), now + 300)
    recovered = feed.close_frame(now + 310)
    assert recovered.book and recovered.gap_before
    assert recovered.book_received_ms < recovered.timestamp_ms < recovered.book_source_ms
    assert feed.counts["forward_book_stamps"] == 1
