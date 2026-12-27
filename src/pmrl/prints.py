"""Paper fills from subsequent public trades in one subscribed outcome.

The collector filters by token before building Frames. See docs/prints.md
for the queue assumptions and what public prints cannot establish.
"""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from decimal import Decimal
from math import isclose

from pmrl.flow import Frame, Trade
from pmrl.market import Ledger, midpoint, observe, quotes
from pmrl.replay import Record, _nonnegative_integer, _validate_settlement, validate_snapshot
from pmrl.replay import _match as _match_book
from pmrl.spec import Action, BookSnapshot, MarketConfig, Policy


@dataclass
class _Order:
    price: float
    sign: int  # +1 buys on our bid, -1 sells on our ask
    ahead: Decimal | None  # Unknown at prices away from the visible best.
    through: Decimal = Decimal(0)
    equal: Decimal = Decimal(0)
    filled: bool = False


def _post(action: Action, book: BookSnapshot, inventory: int, config: MarketConfig):
    """Key orders by the opposite aggressor side in the trade tape."""
    bid, ask = quotes(action, book, inventory, config)
    orders = {}
    if bid is not None:
        joined = abs(bid - book.bid) < book.tick_size / 2
        orders["SELL"] = _Order(bid, 1, Decimal(str(book.bid_size)) if joined else None)
    if ask is not None:
        joined = abs(ask - book.ask) < book.tick_size / 2
        orders["BUY"] = _Order(ask, -1, Decimal(str(book.ask_size)) if joined else None)
    return orders, bid, ask


def _timing(
    trade: Trade, now: int, previous_ms: int | None, latency_ms: int, counts: Counter
) -> str | None:
    """Audit both clocks before consulting book availability, policy or order state."""
    if not _nonnegative_integer(trade.received_ms) or not _nonnegative_integer(trade.source_ms):
        return "invalid_timestamp"
    counts["source_ahead_of_receipt"] += int(trade.source_ms > trade.received_ms)
    counts["future_source_prints"] += int(trade.source_ms > now)
    counts["future_receipt_prints"] += int(trade.received_ms > now)
    if trade.source_ms > now:
        return "future_source"
    if trade.received_ms > now:
        return "future_receipt"
    if previous_ms is None:
        return "first_frame"
    if trade.received_ms <= previous_ms:
        return "outside_interval"
    activation = previous_ms + latency_ms
    if trade.received_ms <= activation:
        return "receipt_before_activation"
    if trade.source_ms <= activation:
        return "source_before_activation"
    return None


def _apply(
    trade: Trade,
    order: _Order,
    tick: float,
    rule: str,
    order_size: int,
    counts: Counter,
    fills: list[Record],
) -> str | None:
    """Add qualifying volume for one side. Decimal sums preserve fractional shares."""
    if order.filled:
        return "already_filled"
    if (
        type(trade.price) not in (float, int)
        or not 0 < trade.price < 1
        or type(trade.size) not in (float, int)
        or not 0 < trade.size < 1e308
    ):
        return "invalid_price_or_size"
    ticks = trade.price / tick
    if not isclose(ticks, round(ticks), rel_tol=1e-15, abs_tol=1e-7):
        return "off_grid"
    distance = order.sign * (order.price - trade.price)
    if distance < -tick / 2:
        return "miss"
    if distance > tick / 2:
        counts["through_prints"] += 1
        order.through += Decimal(str(trade.size))
    else:
        counts["touches"] += 1
        if rule == "through":
            return "touch_excluded"
        if rule == "queue" and order.ahead is None:
            return "unknown_queue"
        order.equal += Decimal(str(trade.size))

    # Through prints always count. Queue depth consumes only equal-price volume.
    ahead = order.ahead if rule == "queue" and order.ahead is not None else 0
    if order.through + max(0, order.equal - ahead) >= order_size:
        order.filled = True
        basis = "through" if order.through >= order_size else "touch_assisted"
        counts[f"{basis}_fills"] += 1
        counts["buy_fills" if order.sign == 1 else "sell_fills"] += 1
        fills.append(
            {
                "received_ms": trade.received_ms,
                "source_ms": trade.source_ms,
                "quantity": order.sign * order_size,
                "price": order.price,
                "basis": basis,
            }
        )
    return None


def _snapshot(
    frame: Frame,
    previous_ms: int,
    orders: dict[str, _Order],
    size: int,
    latency_ms: int,
    counts: Counter,
    events: Counter,
) -> list[Record]:
    """One diagnostic per contiguous interval, even when no side was quoted."""
    received, source = frame.book_received_ms, frame.book_source_ms
    if received is None or source is None:
        events["missing_time"] += 1
    elif source > frame.timestamp_ms or received > frame.timestamp_ms:
        events["future_stamp"] += 1
    elif received <= previous_ms:
        events["no_update"] += 1
    elif source <= previous_ms:
        events["pre_quote_source"] += 1
    elif min(received, source) <= previous_ms + latency_ms:
        events["before_activation"] += 1
    else:
        bid = orders["SELL"].price if "SELL" in orders else None
        ask = orders["BUY"].price if "BUY" in orders else None
        status, quantity, price = _match_book((bid, ask), frame.book, size, previous_ms, latency_ms)
        events[status] += 1
        counts["touches"] += int(status == "touch")
        if quantity:
            counts["through_fills"] += 1
            counts["buy_fills" if quantity > 0 else "sell_fills"] += 1
            return [
                {
                    "received_ms": received,
                    "source_ms": source,
                    "quantity": quantity,
                    "price": price,
                    "basis": "snapshot",
                }
            ]
    return []


def _match(
    frame: Frame,
    previous_ms: int | None,
    status: str,
    orders: dict[str, _Order],
    rule: str,
    latency_ms: int,
    size: int,
    counts: Counter,
    drops: Counter,
    events: Counter,
) -> list[Record]:
    """Only a contiguous interval may match. Consume prints in local receipt order."""
    fills = []
    last_receipt = -1
    for trade in frame.trades:
        counts["prints"] += 1
        reason = _timing(trade, frame.timestamp_ms, previous_ms, latency_ms, counts)
        if reason is None and trade.received_ms < last_receipt:
            reason = "receipt_regression"
        if reason is None:
            last_receipt = trade.received_ms
            if status != "ok":
                reason = status
            elif rule == "snapshot":
                reason = "snapshot_only"
            elif trade.side not in ("BUY", "SELL"):
                reason = "invalid_side"
            elif trade.side not in orders:
                reason = "no_quote"
            else:
                reason = _apply(
                    trade, orders[trade.side], frame.book.tick_size, rule, size, counts, fills
                )
        if reason is None:
            counts["eligible_prints"] += 1
        else:
            drops[reason] += 1
    if rule == "snapshot" and status == "ok":
        return _snapshot(frame, previous_ms, orders, size, latency_ms, counts, events)
    counts["underfilled_sides"] += sum(
        not order.filled and (order.through > 0 or order.equal > 0) for order in orders.values()
    )
    return fills


def _stale(frame: Frame, max_age: int, counts: Counter) -> bool:
    received = frame.book_received_ms
    source = frame.book_source_ms if frame.book_source_ms is not None else frame.book.source_ms
    stamps = [t for t in (received, source) if t is not None]
    if not all(_nonnegative_integer(t) for t in stamps):
        raise ValueError("invalid book timestamp")
    if not stamps:
        counts["unknown_book_age"] += 1
        return False
    # Match the collector's clock-skew tolerance for already visible books only.
    # A future exchange stamp is never evidence of execution in _snapshot.
    counts["future_books"] += int(source is not None and source > frame.timestamp_ms)
    if received is not None and received > frame.timestamp_ms:
        counts["future_receipt_books"] += 1
        return True
    if source is not None and source > (
        frame.timestamp_ms if received is None else received + 1000
    ):
        return True
    return frame.timestamp_ms - min(stamps) > max_age


def print_replay(
    frames: Iterable[Frame],
    policy: Policy,
    config: MarketConfig,
    *,
    session_ms: tuple[int, int],
    rule: str = "queue",
    latency_ms: int = 250,
    settlement: int | None = None,
    on_step: Callable[[Record], None] | None = None,
    max_gap_ms: int = 1500,
    max_book_age_ms: int = 2000,
) -> Record:
    """Replay one outcome in [start, end). No action reaches a trading venue."""
    if rule not in ("snapshot", "through", "queue", "front"):
        raise ValueError("rule must be snapshot, through, queue or front")
    if (
        not isinstance(session_ms, tuple)
        or len(session_ms) != 2
        or not all(_nonnegative_integer(t) for t in session_ms)
        or session_ms[0] >= session_ms[1]
    ):
        raise ValueError("session_ms must be (start, end) with start < end")
    if not all(_nonnegative_integer(t) for t in (latency_ms, max_gap_ms, max_book_age_ms)):
        raise ValueError("latency and age limits must be nonnegative integer milliseconds")
    if not max_gap_ms:
        raise ValueError("max_gap_ms must be positive")
    _validate_settlement(settlement)
    start, end = session_ms
    ledger = Ledger()
    counts, drops, events = Counter(), Counter(), Counter()
    orders = {}
    token = previous_ms = previous_book = mark = mark_ms = None
    risk_cost = 0.0

    for frame in frames:
        now, book = frame.timestamp_ms, frame.book
        if not _nonnegative_integer(now) or not start <= now < end:
            raise ValueError("frame outside session_ms [start, end)")
        if previous_ms is not None and now <= previous_ms:
            raise ValueError("frame times must increase strictly")
        if type(frame.gap_before) is not bool:
            raise ValueError("gap_before must be a boolean")
        counts["frames"] += 1
        gap = frame.gap_before or (previous_ms is not None and now - previous_ms > max_gap_ms)
        if book is not None:
            validate_snapshot(book)
            if book.timestamp_ms != now:
                raise ValueError("book timestamp must match frame")
            if token is not None and token != book.token_id:
                raise ValueError("all frames must share a single token_id")
            token = book.token_id
            gap = gap or book.gap_before
        tick_change = (
            previous_book is not None
            and book is not None
            and previous_book.tick_size != book.tick_size
        )
        counts["gaps"] += int(gap)
        counts["tick_changes"] += int(tick_change)
        if book is None:
            status = "missing_book"
        elif _stale(frame, max_book_age_ms, counts):
            status = "stale_book"
            book = None
        elif gap:
            status = "gap"
        elif previous_book is None:
            status = "start" if previous_ms is None else "resume"
        elif tick_change:
            status = "tick_change"
        else:
            status = "ok"
            counts["eligible_quotes"] += len(orders)
        counts[status] += 1

        before = ledger.equity(mark or 0.0)
        fills = _match(
            frame,
            previous_ms,
            status,
            orders,
            rule,
            latency_ms,
            config.order_size,
            counts,
            drops,
            events,
        )
        for fill in fills:
            ledger.fill(fill["quantity"], fill["price"], config.fee)
            counts["peak"] = max(counts["peak"], abs(ledger.inventory))
        risk = config.risk_penalty * ledger.inventory**2 if previous_ms is not None else 0.0
        risk_cost += risk

        # All prior quotes expire. Only now may the current public book inform a decision.
        orders = {}
        action = bid = ask = None
        if book is not None:
            mark, mark_ms = midpoint(book), now
            prior = midpoint(previous_book) if status == "ok" else mark
            state = observe(book, ledger.inventory, (end - now) / (end - start), prior, config)
            action = Action(policy.act(state))
            orders, bid, ask = _post(action, book, ledger.inventory, config)
            counts["quotes"] += len(orders)
            counts["decisions"] += 1
        previous_ms, previous_book = now, book
        if on_step is not None:
            pnl = ledger.equity(mark or 0.0)
            on_step(
                {
                    "timestamp_ms": now,
                    "token_id": token,
                    "status": status,
                    "prints": len(frame.trades),
                    "fills": fills,
                    "fill_quantity": sum(f["quantity"] for f in fills),
                    "filled_shares": len(fills) * config.order_size,
                    "mark": mark,
                    "cash": ledger.cash,
                    "fees": ledger.fees,
                    "inventory": ledger.inventory,
                    "pnl": pnl,
                    "reward": pnl - before - risk,
                    "action": action.name.lower() if action is not None else None,
                    "quote_bid": bid,
                    "quote_ask": ask,
                }
            )

    if previous_ms is None:
        raise ValueError("cannot replay an empty frame stream")
    inventory = ledger.inventory
    marked = ledger.equity(mark or 0.0)
    settled = None if settlement is None else ledger.settle(settlement)
    pnl = marked if settled is None else settled
    fills = counts["buy_fills"] + counts["sell_fills"]
    status = "ok" if mark_ms == previous_ms else "stale_end"
    return {
        "token_id": token,
        "status": "no_usable_book" if mark is None else status,
        "rule": rule,
        "latency_ms": latency_ms,
        "frames": counts["frames"],
        "decisions": counts["decisions"],
        "usable_intervals": counts["ok"],
        "gaps": counts["gaps"],
        "missing_books": counts["missing_book"],
        "stale_books": counts["stale_book"],
        "future_books": counts["future_books"],
        "future_receipt_books": counts["future_receipt_books"],
        "snapshot_events": dict(events),
        "unknown_book_age": counts["unknown_book_age"],
        "tick_changes": counts["tick_changes"],
        "quotes": counts["quotes"],
        "eligible_quotes": counts["eligible_quotes"],
        "prints": counts["prints"],
        "eligible_prints": counts["eligible_prints"],
        "dropped_prints": sum(drops.values()),
        "drop_reasons": dict(drops),
        "future_source_prints": counts["future_source_prints"],
        "future_receipt_prints": counts["future_receipt_prints"],
        "source_ahead_of_receipt": counts["source_ahead_of_receipt"],
        "touches": counts["touches"],
        "through_prints": counts["through_prints"],
        "underfilled_sides": counts["underfilled_sides"],
        "fills": fills,
        "through_fills": counts["through_fills"],
        "touch_assisted_fills": counts["touch_assisted_fills"],
        "buy_fills": counts["buy_fills"],
        "sell_fills": counts["sell_fills"],
        "fill_quantity": inventory,
        "filled_shares": fills * config.order_size,
        "max_abs_inventory": counts["peak"],
        "inventory_before_close": inventory,
        "inventory": ledger.inventory,
        "cash": ledger.cash,
        "fees": ledger.fees,
        "mark": mark,
        "mark_timestamp_ms": mark_ms,
        "last_timestamp_ms": previous_ms,
        "settlement": settlement,
        "mark_to_market_pnl": marked,
        "settled_pnl": settled,
        "pnl": pnl,
        "risk_cost": risk_cost,
        "reward": pnl - risk_cost,
    }
