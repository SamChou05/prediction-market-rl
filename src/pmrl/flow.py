"""One anonymous public market stream. Each frame closes an observation interval."""

from dataclasses import dataclass

from pmrl.spec import BookSnapshot


@dataclass(frozen=True)
class Trade:
    received_ms: int
    source_ms: int
    price: float
    size: float
    side: str  # Uppercase aggressor BUY or SELL of the subscribed outcome.


@dataclass(frozen=True)
class Frame:
    timestamp_ms: int  # Local clock when closing this interval and making the next decision.
    book: BookSnapshot | None  # timestamp_ms matches frame. source_ms=None (receipt-clock analysis).
    trades: tuple[Trade, ...]  # Received after the previous decision up to and including this one.
    gap_before: bool = False  # Do not match or infer inventory changes during a broken interval.
    book_received_ms: int | None = None  # Local receipt of the latest applied book event.
    book_source_ms: int | None = None  # Exchange stamp, may differ from local clock.
