"""A causal, read-only top-of-book replay and streaming paper trader.

The observations alone cannot establish that an order filled. Our strict
price-through rule is a scenario, not an exchange simulator. See docs/replay.md.
"""

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from pmrl.market import Ledger, midpoint, observe, quotes
from pmrl.spec import Action, BookSnapshot, MarketConfig, Policy

type Record = dict[str, Any]
type Quote = tuple[float | None, float | None]
_NO_QUOTE: Quote = (None, None)


def _nonnegative_integer(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _validate_settlement(settlement: int | None) -> None:
    if settlement is not None and (type(settlement) is not int or settlement not in (0, 1)):
        raise ValueError("settlement must be 0, 1, or None")


def validate_snapshot(book: BookSnapshot) -> None:
    """Check a single observation. Sequence and freshness checks happen at replay time."""
    if not isinstance(book.token_id, str) or not book.token_id.strip():
        raise ValueError("token_id must be a nonempty string")
    if type(book.gap_before) is not bool:
        raise ValueError("gap_before must be a boolean")
    if not _nonnegative_integer(book.timestamp_ms):
        raise ValueError("timestamp_ms must be a nonnegative integer")
    if book.source_ms is not None and (
        not _nonnegative_integer(book.source_ms) or book.source_ms > book.timestamp_ms
    ):
        raise ValueError("source_ms must be a nonnegative integer no later than timestamp_ms")

    for field in ("bid", "ask", "bid_size", "ask_size", "tick_size"):
        value = getattr(book, field)
        if type(value) not in (float, int) or not 0 < value < 1e308:
            raise ValueError(f"{field} must be a positive finite number")
    if not 0 < book.bid < book.ask < 1:
        raise ValueError("prices must satisfy 0 < bid < ask < 1")
    if not 1e-12 <= book.tick_size <= 0.5:
        raise ValueError("tick_size must be between 1e-12 and 0.5")
    for price in (book.bid, book.ask):
        ticks = price / book.tick_size
        if not math.isclose(ticks, round(ticks), abs_tol=1e-7, rel_tol=1e-15):
            raise ValueError("bid and ask must be multiples of tick_size")


def read_books(path: Path) -> Iterator[BookSnapshot]:
    """Read a single-token UTF-8 JSON Lines tape lazily, with line numbers on errors."""
    previous = None
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                book = BookSnapshot(**row)
                validate_snapshot(book)
                _validate_sequence(previous, book)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            yield book
            previous = book


def _validate_sequence(previous: BookSnapshot | None, book: BookSnapshot) -> None:
    if previous is None:
        return
    if book.token_id != previous.token_id:
        raise ValueError("each replay must use exactly one token_id")
    if book.timestamp_ms <= previous.timestamp_ms:
        raise ValueError("timestamp_ms must be strictly increasing")


def _match(
    quote: Quote, book: BookSnapshot, size: int, placed_at: int, latency_ms: int
) -> tuple[str, int, float | None]:
    """Use only the *old* quote and the *new* visible opposite-side liquidity."""
    bid, ask = quote
    if quote == _NO_QUOTE:
        return "no_quote", 0, None
    # A half-tick buffer distinguishes a strict move from float noise at equality.
    half_tick = book.tick_size / 2
    if bid is not None and book.ask < bid - half_tick:
        price, quantity, depth = bid, size, book.ask_size
    elif ask is not None and book.bid > ask + half_tick:
        price, quantity, depth = ask, -size, book.bid_size
    elif (bid is not None and abs(book.ask - bid) < half_tick) or (
        ask is not None and abs(book.bid - ask) < half_tick
    ):
        return "touch", 0, None
    else:
        return "miss", 0, None
    event_ms = book.timestamp_ms if book.source_ms is None else book.source_ms
    if event_ms <= placed_at:
        return "pre_quote_cross", 0, None
    if event_ms <= placed_at + latency_ms:
        return "latency_cross", 0, None
    if depth < size:
        return "insufficient_size", 0, None
    return "fill", quantity, price


class ReplayEngine:
    """One paper account for a chronological stream of snapshots of one token."""

    def __init__(
        self,
        policy: Policy,
        config: MarketConfig,
        *,
        max_gap_ms: int = 60_000,
        max_age_ms: int = 60_000,
        latency_ms: int = 0,
        session_ms: tuple[int, int] | None = None,
    ) -> None:
        if not _nonnegative_integer(max_gap_ms) or max_gap_ms == 0:
            raise ValueError("max_gap_ms must be a positive integer")
        if not _nonnegative_integer(max_age_ms):
            raise ValueError("max_age_ms must be a nonnegative integer")
        if not _nonnegative_integer(latency_ms):
            raise ValueError("latency_ms must be a nonnegative integer")
        if session_ms is not None and (
            not isinstance(session_ms, tuple)
            or len(session_ms) != 2
            or not all(_nonnegative_integer(t) for t in session_ms)
            or session_ms[0] >= session_ms[1]
        ):
            raise ValueError("session_ms must be a (start, end) pair with start < end")
        self.session_ms = session_ms
        self.policy = policy
        self.config = config
        self.max_gap_ms = max_gap_ms
        self.max_age_ms = max_age_ms
        self.latency_ms = latency_ms
        self.ledger = Ledger()
        self._previous: BookSnapshot | None = None
        self._source_watermark = -1
        self._mark: float | None = None
        self._mark_timestamp_ms: int | None = None
        self._quote = _NO_QUOTE
        self._counts: Counter[str] = Counter()
        self._risk_cost = 0.0
        self._peak_inventory = 0
        self._finished = False

    def observe(self, book: BookSnapshot) -> Record:
        """Resolve one interval, mark current inventory, then quote for the next interval."""
        if self._finished:
            raise ValueError("cannot observe after finish")
        validate_snapshot(book)
        if self.session_ms is not None and not (
            self.session_ms[0] <= book.timestamp_ms < self.session_ms[1]
        ):
            raise ValueError("snapshot outside session_ms [start, end)")
        previous = self._previous
        _validate_sequence(previous, book)

        gap = previous is not None and (
            book.gap_before or book.timestamp_ms - previous.timestamp_ms > self.max_gap_ms
        )
        tick_change = previous is not None and book.tick_size != previous.tick_size
        stale = book.source_ms is not None and (
            book.timestamp_ms - book.source_ms > self.max_age_ms
            or book.source_ms < self._source_watermark
        )
        if book.source_ms is not None:
            self._source_watermark = max(self._source_watermark, book.source_ms)
        else:
            self._counts["unknown_source"] += 1

        # A new price grid or a break in coverage cancels the prior orders.
        self._counts["gaps"] += int(gap)
        self._counts["tick_changes"] += int(tick_change)
        quantity, price = 0, None
        if stale:
            status = "stale"
        elif previous is None:
            status = "start"
        elif gap:
            status = "gap"
        elif tick_change:
            status = "tick_change"
        else:
            status, quantity, price = _match(
                self._quote, book, self.config.order_size, previous.timestamp_ms, self.latency_ms
            )
        self._counts[status] += 1

        old_equity = self.ledger.equity(self._mark or 0.0)
        if price is not None:
            self.ledger.fill(quantity, price, self.config.fee)
            self._counts["buy_fills" if quantity > 0 else "sell_fills"] += 1
            self._peak_inventory = max(self._peak_inventory, abs(self.ledger.inventory))
        # The first row has no prior interval. Every later row carries inventory risk,
        # even when quotes expire. Settlement, if requested, happens only in finish().
        risk = self.config.risk_penalty * self.ledger.inventory**2 if previous else 0.0
        self._risk_cost += risk

        action = None
        self._quote = _NO_QUOTE
        if not stale:
            mid = midpoint(book)
            # No one-step return across gaps, skipped rows or tick changes.
            contiguous = (
                previous is not None
                and previous.timestamp_ms == self._mark_timestamp_ms
                and not gap
                and not tick_change
            )
            previous_mid = self._mark if contiguous and self._mark is not None else mid
            self._mark = mid
            self._mark_timestamp_ms = book.timestamp_ms
            if self.session_ms is None:
                left = max(0.0, 1 - self._counts["snapshots"] / self.config.steps)
            else:
                start, end = self.session_ms
                left = (end - book.timestamp_ms) / (end - start)
            state = observe(book, self.ledger.inventory, left, previous_mid, self.config)
            action = Action(self.policy.act(state))
            self._quote = quotes(action, book, self.ledger.inventory, self.config)
            self._counts["decisions"] += 1
            self._counts["decisions_past_horizon"] += int(left == 0)
            self._counts["quotes"] += sum(p is not None for p in self._quote)

        self._previous = book
        self._counts["snapshots"] += 1
        pnl = self.ledger.equity(self._mark or 0.0)
        return {
            "timestamp_ms": book.timestamp_ms,
            "source_ms": book.source_ms,
            "token_id": book.token_id,
            "bid": book.bid,
            "ask": book.ask,
            "status": status,
            "fill_quantity": quantity,
            "fill_price": price,
            "mark": self._mark,
            "cash": self.ledger.cash,
            "inventory": self.ledger.inventory,
            "fees": self.ledger.fees,
            "pnl": pnl,
            "reward": pnl - old_equity - risk,
            "action": action.name.lower() if action is not None else None,
            "quote_bid": self._quote[0],
            "quote_ask": self._quote[1],
        }

    def finish(self, settlement: int | None = None) -> Record:
        """Expire any outstanding quotes. Report both mark and optional realized settlement."""
        if self._finished:
            raise ValueError("already finished")
        if self._previous is None:
            raise ValueError("cannot replay an empty stream")
        _validate_settlement(settlement)
        self._finished = True
        self._quote = _NO_QUOTE
        inventory_before_close = self.ledger.inventory
        marked = self.ledger.equity(self._mark or 0.0)
        pnl = marked if settlement is None else self.ledger.settle(settlement)
        counts = self._counts
        if self._mark_timestamp_ms is None:
            status = "all_stale"
        elif self._mark_timestamp_ms != self._previous.timestamp_ms:
            status = "stale_end"
        else:
            status = "ok"
        return {
            "token_id": self._previous.token_id,
            "status": status,
            "last_timestamp_ms": self._previous.timestamp_ms,
            "snapshots": counts["snapshots"],
            "decisions": counts["decisions"],
            "decisions_past_horizon": counts["decisions_past_horizon"],
            "quotes": counts["quotes"],
            "fills": counts["fill"],
            "buy_fills": counts["buy_fills"],
            "sell_fills": counts["sell_fills"],
            "filled_shares": counts["fill"] * self.config.order_size,
            "gaps": counts["gaps"],
            "stale": counts["stale"],
            "unknown_source": counts["unknown_source"],
            "tick_changes": counts["tick_changes"],
            "touches": counts["touch"],
            "insufficient_size": counts["insufficient_size"],
            "pre_quote_crosses": counts["pre_quote_cross"],
            "latency_crosses": counts["latency_cross"],
            "max_abs_inventory": self._peak_inventory,
            "inventory_before_close": inventory_before_close,
            "inventory": self.ledger.inventory,
            "cash": self.ledger.cash,
            "fees": self.ledger.fees,
            "mark": self._mark,
            "mark_timestamp_ms": self._mark_timestamp_ms,
            "settlement": settlement,
            "mark_to_market_pnl": marked,
            "pnl": pnl,
            "risk_cost": self._risk_cost,
            "reward": pnl - self._risk_cost,
        }


def replay(
    snapshots: Iterable[BookSnapshot],
    policy: Policy,
    config: MarketConfig,
    *,
    settlement: int | None = None,
    max_gap_ms: int = 60_000,
    max_age_ms: int = 60_000,
    latency_ms: int = 0,
    session_ms: tuple[int, int] | None = None,
    on_step: Callable[[Record], None] | None = None,
) -> Record:
    """Run a finite tape or consume a live feed without preloading future observations."""
    _validate_settlement(settlement)
    engine = ReplayEngine(
        policy,
        config,
        max_gap_ms=max_gap_ms,
        max_age_ms=max_age_ms,
        latency_ms=latency_ms,
        session_ms=session_ms,
    )
    for book in snapshots:
        row = engine.observe(book)
        if on_step is not None:
            on_step(row)
    return engine.finish(settlement)
