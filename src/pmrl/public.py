"""Public, unauthenticated Polymarket reads. No account operations."""

import json
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, TextIO

import httpx

from pmrl.spec import BookSnapshot

MARKETS = "https://gamma-api.polymarket.com/markets"
BOOK = "https://clob.polymarket.com/book"


@dataclass(frozen=True)
class Contract:
    question: str
    token_id: str
    end_date: str
    market_id: str


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError("expected a string list")
    return value


def _valid_token(token_id: str) -> bool:
    return (
        isinstance(token_id, str)
        and token_id.isascii()
        and token_id.isdigit()
        and (len(token_id) <= 78 and 0 < int(token_id) < 2**256)
    )


def discover(client: httpx.Client, limit: int = 10) -> list[Contract]:
    """Find the YES leg of tradeable binary contracts, ordered by reported volume."""
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    response = client.get(
        MARKETS,
        params={
            "active": "true",
            "closed": "false",
            "order": "volume24hr",
            "ascending": "false",
            "limit": 100,
        },
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise ValueError("unexpected markets response")
    result = []
    for row in rows:
        if not isinstance(row, dict) or row.get("acceptingOrders") is not True:
            continue
        if row.get("closed") or not row.get("active") or not row.get("enableOrderBook"):
            continue
        try:
            labels = [label.casefold() for label in _strings(row["outcomes"])]
            tokens = _strings(row["clobTokenIds"])
            if sorted(labels) != ["no", "yes"] or len(tokens) != 2:
                continue
            token = tokens[labels.index("yes")]
            if _valid_token(token) and isinstance(row["question"], str):
                result.append(
                    Contract(row["question"], token, str(row.get("endDate", "")), str(row["id"]))
                )
        except (KeyError, ValueError):
            continue  # Skip malformed metadata. Never guess an outcome's token.
        if len(result) == limit:
            break
    return result


def _positive(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("unexpected boolean")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("expected a positive finite number")
    return number


def _level(levels: Any, *, bid: bool) -> tuple[float, float]:
    if not isinstance(levels, list) or not levels:
        raise ValueError("need both sides of the book")
    entries = [(_positive(level["price"]), _positive(level["size"])) for level in levels]
    price = (max if bid else min)(p for p, _ in entries)
    return price, sum(size for p, size in entries if p == price)


def parse_book(payload: Any, token_id: str, received_ms: int) -> BookSnapshot:
    """Select best prices by value, even if levels arrive in reverse order."""
    if not isinstance(payload, dict) or payload.get("asset_id") != token_id:
        raise ValueError("unexpected order book token")
    try:
        bid, bid_size = _level(payload["bids"], bid=True)
        ask, ask_size = _level(payload["asks"], bid=False)
        source = str(payload["timestamp"])
        if not source.isdigit() or len(source) != 13:
            raise ValueError("timestamp must be Unix milliseconds")
        book = BookSnapshot(
            received_ms,
            token_id,
            bid,
            ask,
            bid_size,
            ask_size,
            _positive(payload["tick_size"]),
            int(source),
        )
    except (KeyError, TypeError, OverflowError, ValueError) as exc:
        raise ValueError(f"invalid book payload: {exc}") from exc
    from pmrl.replay import validate_snapshot

    validate_snapshot(book)
    return book


def poll(
    client: httpx.Client,
    token_id: str,
    *,
    count: int,
    interval: float = 5.0,
    on_error: Callable[[str], None] | None = None,
    deadline: float | None = None,
) -> Iterator[BookSnapshot]:
    """Bound the number of GETs, even with outages. Skip bad samples and report gaps."""
    if not _valid_token(token_id):
        raise ValueError("expected a decimal token ID")
    if count < 1 or not math.isfinite(interval) or interval < 1:
        raise ValueError("count must be positive and interval at least one second")
    consecutive_errors = 0
    for i in range(count):
        if i:
            delay = max(interval, min(2**consecutive_errors, 60))
            time.sleep(delay if deadline is None else min(delay, max(0.0, deadline - time.time())))
        if deadline is not None and time.time() >= deadline:
            return
        try:
            response = client.get(BOOK, params={"token_id": token_id})
            received_ms = time.time_ns() // 1_000_000
            response.raise_for_status()
            snapshot = parse_book(response.json(), token_id, received_ms)
        except (httpx.HTTPError, ValueError) as exc:
            consecutive_errors += 1
            if on_error is not None:
                on_error(f"sample {i + 1}/{count}: {exc}")
            if consecutive_errors >= 5 or i + 1 == count and consecutive_errors == count:
                raise
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
                401,
                403,
                404,
            ):
                raise
            continue
        if consecutive_errors:
            snapshot = replace(snapshot, gap_before=True)
        consecutive_errors = 0
        yield snapshot


def record(books: Iterator[BookSnapshot], output: Path) -> Iterator[BookSnapshot]:
    """Persist every valid observation before yielding it for paper evaluation."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for book in books:
            write_row(stream, asdict(book))
            yield book


def write_row(stream: TextIO, row: dict) -> None:
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()
