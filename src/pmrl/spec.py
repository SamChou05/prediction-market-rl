"""Shared public types for training, evaluation, and market replay."""

from dataclasses import dataclass
from enum import IntEnum
from math import isfinite
from numbers import Integral
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Observation = NDArray[np.float32]
FEATURES = ("mid", "spread", "inventory_fraction", "time_left", "mid_change", "imbalance")


class Action(IntEnum):
    IDLE = 0
    JOIN = 1
    WIDE = 2
    BID = 3
    ASK = 4
    LEAN_BUY = 5
    LEAN_SELL = 6


class Policy(Protocol):
    def act(self, observation: Observation) -> int: ...


@dataclass(frozen=True)
class MarketConfig:
    steps: int = 60
    max_inventory: int = 5
    order_size: int = 1
    fee: float = 0.0
    risk_penalty: float = 0.0005
    initial_probability: float = 0.5
    tick_size: float = 0.01
    volatility: float = 0.10
    adverse_selection: float = 0.35
    arrival_rate: float = 0.65

    def __post_init__(self) -> None:
        for name in ("steps", "max_inventory", "order_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.order_size > self.max_inventory:
            raise ValueError("order_size cannot exceed max_inventory")
        for name in ("fee", "risk_penalty", "volatility"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("adverse_selection", "arrival_rate"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be a probability in [0, 1]")
        if not 0 < self.initial_probability < 1:
            raise ValueError("initial_probability must lie strictly between 0 and 1")
        # At least three interior price levels for a bid, midpoint and ask.
        if not 1e-12 <= self.tick_size <= 0.25:
            raise ValueError("tick_size must be between 1e-12 and 0.25")


@dataclass(frozen=True)
class BookSnapshot:
    """One public top-of-book observation, all times in Unix milliseconds."""

    timestamp_ms: int
    token_id: str
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    tick_size: float = 0.01
    source_ms: int | None = None
    gap_before: bool = False
