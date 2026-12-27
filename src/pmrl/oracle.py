"""Exact finite-horizon planning for the static 50-cent version of MarketEnv."""

from math import exp

import numpy as np
from numpy.typing import NDArray

from .market import quotes
from .spec import Action, BookSnapshot, MarketConfig, Observation

# Representative books for pricing only. Depth affects taker direction separately.
_BOOKS = (
    (0.8, BookSnapshot(0, "yes", 0.49, 0.51, 1, 1)),
    (0.2, BookSnapshot(0, "yes", 0.48, 0.52, 1, 1)),
)

# Each depth pair is equally likely. Keep duplicate ratios for their probability
# mass. The two columns are P(taker sells | book) and P(taker buys | book).
_DEPTHS = [(b, a) for b in range(1, 11) for a in range(1, 11)]
_FLOW = np.array([[a / (b + a), b / (b + a)] for b, a in _DEPTHS])
# Recover the exact pair of probabilities from the public float32 imbalance.
_FLOW_BY_IMBALANCE = {
    float(np.float32((b - a) / (b + a))): probabilities
    for (b, a), probabilities in zip(_DEPTHS, _FLOW, strict=True)
}


def _conditional_returns(
    config: MarketConfig, book: BookSnapshot, inventory: int, previous: dict[int, float]
) -> NDArray[np.float64]:
    """Expected reward plus continuation, conditional on each taker direction."""

    def continuation(q: int) -> float:
        return previous[q] - config.risk_penalty * q**2

    no_fill = continuation(inventory)
    result = np.full((2, len(Action)), no_fill)
    for action in Action:
        bid, ask = quotes(action, book, inventory, config)
        for side, (price, best, quantity) in enumerate(
            [(bid, book.bid, config.order_size), (ask, book.ask, -config.order_size)]
        ):
            if price is None:
                continue
            ticks_back = round(abs(price - best) / config.tick_size)
            fill_probability = config.arrival_rate * exp(-ticks_back)
            edge = quantity * (0.5 - price) - abs(quantity) * config.fee
            filled = edge + continuation(inventory + quantity)
            result[side, action] += fill_probability * (filled - no_fill)
    return result


class BellmanOracle:
    """An optimal causal policy for one restricted simulator, solved without samples.

    Values measure total remaining undiscounted reward relative to current equity.
    The binary payout has zero expected change from marking at 0.50 because the
    outcome is independent of every observed book and fill in this configuration.
    """

    def __init__(self, config: MarketConfig):
        if config.volatility != 0 or config.initial_probability != 0.5 or config.tick_size != 0.01:
            raise ValueError(
                "BellmanOracle requires volatility=0, initial_probability=0.5 and tick_size=0.01"
            )
        self.config = config
        size = config.order_size
        limit = (config.max_inventory // size) * size
        inventories = range(-limit, limit + 1, size)
        self._positions = {float(np.float32(q / config.max_inventory)): q for q in inventories}
        self._horizons = {
            float(np.float32(k / config.steps)): k for k in range(1, config.steps + 1)
        }
        self._values = [dict.fromkeys(inventories, 0.0)]
        self._returns: dict[tuple[int, int, float], NDArray[np.float64]] = {}

        # Work backward from zero decisions remaining. Maximize for each visible
        # book *before* averaging over books. The taker and fill are still unknown.
        for remaining in range(1, config.steps + 1):
            values = {}
            for q in inventories:
                expected = 0.0
                for prob, book in _BOOKS:
                    returns = _conditional_returns(config, book, q, self._values[-1])
                    spread = float(np.float32(book.ask - book.bid))
                    self._returns[remaining, q, spread] = returns
                    scores = _FLOW @ returns  # 100 depth pairs by 7 actions
                    expected += prob * float(scores.max(axis=1).mean())
                values[q] = expected
            self._values.append(values)

    def value(self, remaining: int, inventory: int) -> float:
        """Expected remaining reward before observing the next book."""
        if not 0 <= remaining <= self.config.steps or inventory not in self._values[0]:
            raise ValueError("Expected a valid decision count and inventory on the order grid")
        return self._values[remaining][inventory]

    @property
    def expected_reward(self) -> float:
        """Exact expected episode reward from flat inventory before reset."""
        return self.value(self.config.steps, 0)

    def _scores(self, observation: Observation) -> NDArray[np.float64]:
        mid, spread, position, left, change, imbalance = map(
            float, np.asarray(observation, np.float32)
        )
        if mid != 0.5 or change != 0:
            raise ValueError("Expected a stationary midpoint of 0.5")
        try:
            remaining = self._horizons[left]
            inventory = self._positions[position]
            return _FLOW_BY_IMBALANCE[imbalance] @ self._returns[remaining, inventory, spread]
        except KeyError as exc:
            raise ValueError(
                "Observation outside the configured simulator's decision grid"
            ) from exc

    def action_values(self, observation: Observation) -> dict[Action, float]:
        """Expected reward by current action, followed by optimal decisions."""
        scores = self._scores(observation)
        return {action: float(scores[action]) for action in Action}

    def act(self, observation: Observation) -> int:
        """Pick the best action using only the current public observation."""
        return int(self._scores(observation).argmax())
