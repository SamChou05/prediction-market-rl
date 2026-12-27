"""Common quoting, observation and YES-share accounting for simulation and replay."""

from dataclasses import dataclass
from math import ceil, floor, isfinite
from numbers import Integral

import numpy as np

from .spec import Action, BookSnapshot, MarketConfig, Observation


def midpoint(book: BookSnapshot) -> float:
    return (book.bid + book.ask) / 2


def observe(
    book: BookSnapshot,
    inventory: int,
    time_left: float,
    previous_mid: float,
    config: MarketConfig,
) -> Observation:
    """Use only current and past public data, plus the maker's own position."""
    mid = midpoint(book)
    depth = book.bid_size + book.ask_size
    imbalance = (book.bid_size - book.ask_size) / depth if depth else 0.0
    return np.array(
        [
            mid,
            book.ask - book.bid,
            inventory / config.max_inventory,
            time_left,
            mid - previous_mid,
            imbalance,
        ],
        dtype=np.float32,
    )


# How many ticks farther from the market to place each order. None disables a side.
_OFFSETS = {
    Action.IDLE: (None, None),
    Action.JOIN: (0, 0),
    Action.WIDE: (1, 1),
    Action.BID: (0, None),
    Action.ASK: (None, 0),
    Action.LEAN_BUY: (0, 1),
    Action.LEAN_SELL: (1, 0),
}


def quotes(
    action: int, book: BookSnapshot, inventory: int, config: MarketConfig
) -> tuple[float | None, float | None]:
    """Return passive (bid, ask), suppressing invalid prices and oversized orders."""
    bid_offset, ask_offset = _OFFSETS[Action(action)]
    tick = book.tick_size
    if not 0 <= book.bid < book.ask <= 1 or not 0 < tick < 1:
        raise ValueError("Expected an uncrossed binary book with a positive tick size")

    # Round tick counts before floor/ceil so e.g. 0.29 / 0.01 joins at 29 ticks.
    bid = ask = None
    if bid_offset is not None and inventory + config.order_size <= config.max_inventory:
        level = floor(round(book.bid / tick, 9)) - bid_offset
        if level > 0:
            bid = round(level * tick, 12)
    if ask_offset is not None and inventory - config.order_size >= -config.max_inventory:
        level = ceil(round(book.ask / tick, 9)) + ask_offset
        price = round(level * tick, 12)
        if price < 1:
            ask = price
    return bid, ask


@dataclass
class Ledger:
    """A dollar cash account and a signed number of YES shares, initially flat."""

    inventory: int = 0
    cash: float = 0.0
    fees: float = 0.0

    def fill(self, signed_quantity: int, price: float, fee: float) -> None:
        """Positive quantity buys YES. Fee is a nonnegative dollar cost per share."""
        if not isinstance(signed_quantity, Integral) or signed_quantity == 0:
            raise ValueError("signed_quantity must be a nonzero integer")
        if not 0 <= price <= 1 or not isfinite(fee) or fee < 0:
            raise ValueError("Expected a binary price and a finite nonnegative fee")
        cost = abs(signed_quantity) * fee
        self.inventory += signed_quantity
        self.cash -= signed_quantity * price + cost
        self.fees += cost

    def equity(self, mark: float) -> float:
        """Net dollar value, including unrealized P&L and fees already paid."""
        return self.cash + self.inventory * mark

    def settle(self, outcome: int) -> float:
        """Redeem all signed YES shares at 0 or 1, with no additional fee."""
        if outcome not in (0, 1):
            raise ValueError("outcome must be 0 or 1")
        self.cash = self.equity(outcome)
        self.inventory = 0
        return self.cash
