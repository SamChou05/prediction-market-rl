"""Shared public types for training, evaluation, and market replay."""

from dataclasses import dataclass
from enum import IntEnum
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
