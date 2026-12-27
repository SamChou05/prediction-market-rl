"""Capture a single BTC five-minute Up market from the public market channel."""

import argparse
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from pmrl.flow import Frame, Trade
from pmrl.public import MARKETS, _strings, _valid_token, write_row
from pmrl.replay import validate_snapshot
from pmrl.spec import BookSnapshot

MARKET_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
MAX_BYTES = 250 * 1024**2
MAX_MESSAGE = 1024**2
MAX_AGE_MS = 2_000
MAX_AHEAD_MS = 1_000
TICKS = (0.1, 0.01, 0.001, 0.0001)


@dataclass(frozen=True)
class Market:
    slug: str
    start_ms: int
    end_ms: int
    condition_id: str
    token_id: str
    tick_size: float
    min_size: float


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _number(value: Any, *, zero: bool = False) -> float:
    if type(value) not in (str, int, float):
        raise ValueError("expected a number")
    number = float(value)
    if not math.isfinite(number) or number < 0 or (not zero and number == 0):
        raise ValueError("invalid price or size")
    return number


def _price(value: Any) -> float:
    price = _number(value)
    if price >= 1:
        raise ValueError("price must be inside (0, 1)")
    return price


def _tick(value: Any) -> float:
    tick = _number(value)
    if tick not in TICKS:
        raise ValueError("unrecognized price increment")
    return tick


def _millis(value: Any) -> int:
    if not re.fullmatch(r"[1-9][0-9]{12}", str(value)):
        raise ValueError("expected Unix milliseconds")
    return int(value)


def _event_time(value: str) -> float:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("missing event time zone")
    return stamp.timestamp()


def _slug(start: int) -> str:
    if type(start) is not int or not 10**9 <= start < 10**10 or start % 300:
        raise ValueError("start must be Unix seconds aligned to a five-minute boundary")
    return f"btc-updown-5m-{start}"


def parse_market(row: dict, start: int) -> Market:
    """Use the verified Up label's index. Never infer the outcome from token order."""
    slug = _slug(start)
    try:
        labels = _strings(row["outcomes"])
        tokens = _strings(row["clobTokenIds"])
        if (
            row["slug"] != slug
            or _event_time(row["eventStartTime"]) != start
            or _event_time(row["endDate"]) != start + 300
            or sorted(labels) != ["Down", "Up"]
            or len(tokens) != 2
            or len(set(tokens)) != 2
            or not all(_valid_token(token) for token in tokens)
            or not re.fullmatch(r"0x[0-9a-fA-F]{64}", row["conditionId"])
            or row["closed"] is not False
            or any(row[k] is not True for k in ("active", "acceptingOrders", "enableOrderBook"))
        ):
            raise ValueError("invalid contract")
        return Market(
            slug,
            start * 1000,
            (start + 300) * 1000,
            row["conditionId"],
            tokens[labels.index("Up")],
            _tick(row["orderPriceMinTickSize"]),
            _number(row["orderMinSize"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("could not validate active BTC five-minute Up market") from exc


def _side(side: str) -> str:
    if side not in ("BUY", "SELL"):
        raise ValueError("unexpected market side")
    return side


def _levels(rows: list) -> dict[float, float]:
    if not isinstance(rows, list):
        raise ValueError("invalid book levels")
    result = {}
    for row in rows:
        price = _price(row["price"])
        if price in result:
            raise ValueError("duplicate level in snapshot")
        result[price] = _number(row["size"])
    return result


class _Feed:
    """Apply public messages in receipt order and expose only compact frames."""

    def __init__(self, market: Market, counts: Counter):
        self.market = market
        self.counts = counts
        self.tick = market.tick_size
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.epoch: str | None = None
        self.retired: set[str] = set()
        self.seq: int | None = None
        self.synced = False
        self.gap = False
        self.received = self.source = 0
        self.last_receipt = self.last_decision = 0
        self.trades: list[Trade] = []

    def _invalidate(self, reason: str) -> None:
        self.counts[reason] += 1
        self.synced = False
        self.gap = True
        self.bids.clear()
        self.asks.clear()

    def _advance(self, row: dict, *, snapshot: bool) -> bool:
        """Ignore covered changes. A missing change blocks use until a fresh book."""
        epoch, seq = row.get("epoch"), row.get("seq")
        if epoch is None and seq is None:
            # Subscription snapshots can lack a sequence. After a numbered feed
            # starts, unnumbered changes cannot safely continue the chain.
            self.counts["unnumbered"] += 1
            if self.seq is not None:
                self._invalidate("lost_sequence")
                return False
            return snapshot or self.synced
        if not isinstance(epoch, str) or not epoch or type(seq) is not int or seq < 0:
            raise ValueError("invalid book sequence")
        if epoch in self.retired:
            self.counts["old_epoch"] += 1
            return False
        if self.epoch is not None and self.epoch != epoch:
            self.retired.add(self.epoch)
            self._invalidate("epoch_changes")
        elif self.seq is not None:
            if seq < self.seq or (seq == self.seq and not snapshot):
                self.counts["already_covered"] += 1
                return False
            if seq > self.seq + 1:
                self._invalidate("sequence_gaps")
        self.epoch, self.seq = epoch, seq
        return snapshot or self.synced

    def _snapshot(self, event: dict, received: int, source: int) -> None:
        if not self._advance(event, snapshot=True):
            return
        tick = self.tick if event.get("tick_size") is None else _tick(event["tick_size"])
        if tick != self.tick:
            self.counts["snapshot_tick_updates"] += 1
            self.gap |= bool(self.received)
            self.tick = tick
        self.bids = _levels(event["bids"])
        self.asks = _levels(event["asks"])
        self.received, self.source = received, source
        self.synced = True

    def _changes(self, event: dict, received: int, source: int) -> None:
        changes = event["price_changes"]
        if not isinstance(changes, list) or not changes:
            raise ValueError("missing price changes")
        latest = None
        for row in changes:
            # The complementary outcome often appears in the same update.
            if row["asset_id"] != self.market.token_id:
                continue
            if not self._advance(row, snapshot=False):
                continue
            levels = self.bids if _side(row["side"]) == "BUY" else self.asks
            price, size = _price(row["price"]), _number(row["size"], zero=True)
            if size == 0:
                levels.pop(price, None)
            else:
                levels[price] = size
            latest = row
            self.received, self.source = received, source
            self.counts["applied_changes"] += 1
        # Check the final best prices of a batch, never its intermediate states.
        if self.synced and latest is not None:
            for field, best in (
                ("best_bid", max(self.bids, default=0)),
                ("best_ask", min(self.asks, default=1)),
            ):
                if latest.get(field) is not None and _number(latest[field], zero=True) != best:
                    self._invalidate("best_mismatch")
                    break

    def receive(self, message: str | bytes, received: int) -> None:
        if received < self.last_receipt or received <= self.last_decision:
            raise ValueError("nonmonotone receipt clock")
        self.last_receipt = received
        decoded = json.loads(message)
        events = decoded if isinstance(decoded, list) else [decoded]
        for event in events:
            if event["market"].lower() != self.market.condition_id.lower():
                raise ValueError("wrong market")
            kind = event["event_type"]
            if kind not in ("book", "price_change", "last_trade_price", "tick_size_change"):
                raise ValueError("unexpected public event type")
            if kind != "price_change" and event["asset_id"] != self.market.token_id:
                continue
            self.counts[kind] += 1
            source = _millis(event["timestamp"])
            if source > received + MAX_AHEAD_MS:
                raise ValueError("exchange timestamp too far ahead of receipt clock")
            if source > received:
                self.counts["source_ahead"] += 1
            if received - source > MAX_AGE_MS:
                self._invalidate("stale_events")
                continue
            if kind == "book":
                self._snapshot(event, received, source)
            elif kind == "price_change":
                self._changes(event, received, source)
            elif kind == "tick_size_change":
                self.tick = _tick(event["new_tick_size"])
                self._invalidate("tick_resets")
            elif self.market.start_ms <= received < self.market.end_ms:
                self.trades.append(
                    Trade(
                        received,
                        source,
                        _price(event["price"]),
                        _number(event["size"]),
                        _side(event["side"]),
                    )
                )

    def close_frame(self, now: int) -> Frame:
        if not self.market.start_ms <= now < self.market.end_ms:
            raise ValueError("outside market window")
        if now <= self.last_decision or now < self.last_receipt:
            raise ValueError("nonmonotone decision clock")
        if self.last_decision and now - self.last_decision > 1500:
            self.gap = True
            self.counts["late_frames"] += 1
        if self.synced and now - min(self.received, self.source) > MAX_AGE_MS:
            self._invalidate("stale_books")
        book = None
        if self.synced and not (self.bids and self.asks):
            reason = "one_sided_frames" if self.bids or self.asks else "empty_frames"
            self.counts[reason] += 1
        if self.synced and self.bids and self.asks:
            bid, ask = max(self.bids), min(self.asks)
            book = BookSnapshot(
                now,
                self.market.token_id,
                bid,
                ask,
                self.bids[bid],
                self.asks[ask],
                self.tick,
                gap_before=self.gap,
            )
            try:
                validate_snapshot(book)
            except ValueError:
                self._invalidate("invalid_books")
                book = None
        if book is not None and self.source > now:
            self.counts["forward_book_stamps"] += 1
        result = Frame(
            now,
            book,
            tuple(self.trades),
            self.gap or book is None,
            self.received if book else None,
            self.source if book else None,
        )
        self.last_decision = now
        self.gap = book is None  # Also block matching across the recovery interval.
        self.trades.clear()
        return result


def _check_frame(frame: Frame, previous: Frame | None) -> None:
    now = frame.timestamp_ms
    if type(now) is not int or now <= 0 or type(frame.gap_before) is not bool:
        raise ValueError("invalid decision timestamp or gap flag")
    lower = previous.timestamp_ms if previous else 0
    if now <= lower:
        raise ValueError("decisions must be strictly increasing")
    if previous and (now - lower > 1500 or previous.book is None) and not frame.gap_before:
        raise ValueError("unmarked coverage gap")
    book = frame.book
    if book is None:
        if (
            not frame.gap_before
            or frame.book_received_ms is not None
            or frame.book_source_ms is not None
        ):
            raise ValueError("missing book requires an explicit gap")
    else:
        validate_snapshot(book)
        if (
            book.timestamp_ms != now
            or book.source_ms is not None
            or book.gap_before != frame.gap_before
        ):
            raise ValueError("invalid receipt-clock book")
        if (
            previous
            and previous.book
            and previous.book.tick_size != book.tick_size
            and not frame.gap_before
        ):
            raise ValueError("unmarked tick change")
        received, source = frame.book_received_ms, frame.book_source_ms
        if (
            type(received) is not int
            or type(source) is not int
            or received < 0
            or source < 0
            or (
                previous is not None
                and previous.book_received_ms is not None
                and received < previous.book_received_ms
            )
            or not 0 <= now - received <= MAX_AGE_MS
            or not now - MAX_AGE_MS <= source <= received + MAX_AHEAD_MS
        ):
            raise ValueError("stale or invalid book clocks")

    last = lower
    for trade in frame.trades:
        if (
            type(trade.received_ms) is not int
            or type(trade.source_ms) is not int
            or trade.source_ms < 0
            or not lower < trade.received_ms <= now
            or trade.received_ms < last
            or not -MAX_AHEAD_MS <= trade.received_ms - trade.source_ms <= MAX_AGE_MS
        ):
            raise ValueError("invalid trade chronology")
        if type(trade.price) not in (int, float) or type(trade.size) not in (int, float):
            raise ValueError("expected numeric price and size")
        _side(trade.side)
        _price(trade.price)
        _number(trade.size)
        last = trade.received_ms


def read_frames(path: Path) -> Iterator[Frame]:
    """Check the compact tape in file order. Equal-ms prints retain arrival order."""
    previous = None
    token = None
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                data = json.loads(line)
                if data["book"] is not None:
                    data["book"] = BookSnapshot(**data["book"])
                    token = token or data["book"].token_id
                    if token != data["book"].token_id or not _valid_token(token):
                        raise ValueError("unexpected market token")
                if not isinstance(data["trades"], list):
                    raise ValueError("expected a list of trades")
                data["trades"] = tuple(Trade(**trade) for trade in data["trades"])
                frame = Frame(**data)
                _check_frame(frame, previous)
            except (TypeError, KeyError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path}:{number}: invalid market frame") from exc
            previous = frame
            yield frame


def _collect(ws, market: Market, seconds: int, emit: Callable[[Frame], None], stats: dict) -> None:
    """Bound capture by session cutoff, monotonic time, decision count and bytes."""
    ws.send(json.dumps({"type": "market", "assets_ids": [market.token_id]}))
    feed = _Feed(market, stats["counts"])
    connected = _now_ms()
    start = max(connected, market.start_ms)
    end = min(market.end_ms, start + seconds * 1000)
    if start >= end:
        raise ValueError("market expired before subscription")
    next_frame = min(start + 900, end - 1)
    began = time.monotonic()
    deadline = began + (end - connected) / 1000 + 1
    next_ping = began + 10
    pong_deadline = None
    while stats["frames"] < seconds and next_frame < end:
        now, mono = _now_ms(), time.monotonic()
        if (
            mono >= deadline
            or now < connected
            or abs((now - connected) - 1000 * (mono - began)) > 1000
        ):
            raise TimeoutError("clock drift or capture deadline")
        if now >= end:
            break
        if pong_deadline is not None and mono >= pong_deadline:
            raise TimeoutError("missing market heartbeat")
        if mono >= next_ping:
            ws.send("PING")
            next_ping = mono + 10
            pong_deadline = mono + 5
        if now >= next_frame:
            frame = feed.close_frame(now)
            emit(frame)
            stats["frames"] += 1
            stats["books"] += int(frame.book is not None)
            stats["gaps"] += int(frame.gap_before)
            stats["trades"] += len(frame.trades)
            stats["first_frame_ms"] = stats["first_frame_ms"] or now
            stats["last_frame_ms"] = now
            # Skip missed deadlines. Never fabricate observations or backdate a decision.
            next_frame += (1 + (now - next_frame + 500) // 1000) * 1000
            time.sleep(0.001)  # Begin receiving the next interval in a later millisecond.
            continue
        wait = min((next_frame - now) / 1000, next_ping - mono, (pong_deadline or deadline) - mono)
        # Reserve room for one whole decoded message before receiving it.
        if stats["bytes"] + MAX_MESSAGE > MAX_BYTES:
            raise ValueError("decoded market traffic limit reached")
        try:
            message = ws.recv(timeout=wait, decode=False)
        except TimeoutError:
            continue
        received = _now_ms()
        stats["bytes"] += len(message)
        if stats["bytes"] > MAX_BYTES:
            raise ValueError("decoded market traffic limit reached")
        if received >= end:
            break
        if message == b"PONG":
            stats["counts"]["pongs"] += 1
            pong_deadline = None
        else:
            feed.receive(message, received)
    if not stats["books"]:
        raise ValueError("no usable book frames")


def _subscribe(market: Market, seconds: int, emit: Callable[[Frame], None], stats: dict) -> None:
    try:
        from websockets.sync.client import connect
    except ImportError as exc:
        raise ImportError("Use uv sync --extra stream to install websockets") from exc

    with connect(
        MARKET_WS,
        open_timeout=5,
        close_timeout=1,
        ping_interval=None,
        max_size=MAX_MESSAGE,
        max_queue=32,
    ) as ws:
        _collect(ws, market, seconds, emit, stats)


def _stats(seconds: int) -> dict:
    return {
        "status": "recording",
        "requested_seconds": seconds,
        "market": None,
        "frames": 0,
        "books": 0,
        "trades": 0,
        "gaps": 0,
        "bytes": 0,
        "first_frame_ms": None,
        "last_frame_ms": None,
        "counts": Counter(),
    }


def record(start: int, out: Path, seconds: int = 300) -> dict:
    """Capture one public market, refusing to overwrite tape or status files."""
    slug = _slug(start)
    if type(seconds) is not int or not 1 <= seconds <= 300:
        raise ValueError("seconds must be an integer from 1 to 300")
    if not start * 1000 - 30_000 <= _now_ms() < (start + 300) * 1000:
        raise ValueError("choose a current market or one starting within 30 seconds")
    sidecar = out.with_suffix(".metadata.json")
    if out == sidecar or sidecar.exists() or out.exists():
        raise FileExistsError("choose a fresh output and metadata path")
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = _stats(seconds)
    stats["slug"] = slug
    with sidecar.open("x", encoding="utf-8") as meta, out.open("x", encoding="utf-8") as tape:
        write_row(meta, stats)
        try:
            response = httpx.get(f"{MARKETS}/slug/{slug}", timeout=5)
            response.raise_for_status()
            market = parse_market(response.json(), start)
            stats["market"] = asdict(market)
            _subscribe(market, seconds, lambda frame: write_row(tape, asdict(frame)), stats)
            stats["status"] = "complete"
        except BaseException as exc:
            stats.update(status="failed", error=type(exc).__name__)
            raise
        finally:
            meta.seek(0)
            write_row(meta, stats)
            meta.truncate()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True, help="market start in UTC Unix seconds")
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True, help="new compact JSONL tape")
    args = parser.parse_args()
    try:
        stats = record(args.start, args.out, args.seconds)
    except ImportError as exc:
        parser.error(str(exc))
    except Exception as exc:
        # Keep remote payloads, error frames and response bodies out of diagnostics.
        parser.error(f"capture failed ({type(exc).__name__}). Check the time, path and sidecar.")
    print(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    main()
