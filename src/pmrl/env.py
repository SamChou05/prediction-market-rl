"""A small Gymnasium experiment with one passive maker and one binary event."""

from dataclasses import dataclass
from math import exp, floor, log

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from .market import Ledger, midpoint, observe, quotes
from .spec import Action, BookSnapshot, MarketConfig, Observation


@dataclass(frozen=True)
class _Path:
    """Future data are private to the simulator. Policies only receive observations."""

    books: tuple[BookSnapshot, ...]
    taker_buys: NDArray[np.bool_]
    uniforms: NDArray[np.float64]
    outcome: int
    posterior: NDArray[np.float64]  # Before rounding, for training rewards only.


def _draw_path(config: MarketConfig, rng: np.random.Generator) -> _Path:
    """Draw the entire market before any action so policies face paired scenarios."""
    n = config.steps
    p = config.initial_probability
    outcome = int(rng.random() < p)

    # Each Gaussian signal is also its own log likelihood ratio for YES vs NO.
    # The posterior stays in [0, 1] and has no predictable drift from past signals.
    sigma = config.volatility
    signals = sigma * (rng.standard_normal(n) + (outcome - 0.5) * sigma)
    log_odds = log(p / (1 - p)) + np.r_[0.0, np.cumsum(signals)]
    posterior = np.exp(-np.logaddexp(0, -log_odds))

    # Keep both sides strictly inside (0, 1). Near an endpoint only the tight
    # spread fits. A wider spread elsewhere allows the policy to condition on it.
    tick = config.tick_size
    top = floor(round(1 / tick, 9))
    levels = np.clip(np.rint(posterior / tick), 2, top - 2)
    half_spreads = 1 + ((rng.random(n + 1) < 0.2) & (levels > 2) & (levels < top - 2))
    bids = np.round((levels - half_spreads) * tick, 12)
    asks = np.round((levels + half_spreads) * tick, 12)
    depth = rng.integers(1, 11, size=(n + 1, 2)) * config.order_size
    books = tuple(
        BookSnapshot(
            timestamp_ms=i * 1000,
            token_id="synthetic-yes",
            bid=float(bids[i]),
            ask=float(asks[i]),
            bid_size=float(depth[i, 0]),
            ask_size=float(depth[i, 1]),
            tick_size=tick,
        )
        for i in range(n + 1)
    )

    # Noise orders respond to displayed imbalance. Informed takers see the next
    # signal before the maker and tend to buy just before prices rise.
    informed = (rng.random(n) < config.adverse_selection) & (signals != 0)
    noise_buys = rng.random(n) < depth[:-1, 0] / depth[:-1].sum(axis=1)
    taker_buys = np.where(informed, signals > 0, noise_buys)
    return _Path(books, taker_buys, rng.random(n), outcome, posterior)


_DEFAULT_CONFIG = MarketConfig()


class MarketEnv(gym.Env[Observation, int]):
    """One episode ends at resolution. There is no external exchange connection."""

    def __init__(self, config: MarketConfig = _DEFAULT_CONFIG):
        self.config = config
        self.action_space = gym.spaces.Discrete(len(Action))
        self.observation_space = gym.spaces.Box(
            low=np.array([0, 0, -1, 0, -1, -1], dtype=np.float32),
            high=np.ones(6, dtype=np.float32),
            dtype=np.float32,
        )
        self._index = config.steps  # A reset is required before the first action.
        self._path: _Path
        self.ledger = Ledger()

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[Observation, dict]:
        super().reset(seed=seed)
        self._path = _draw_path(self.config, self.np_random)
        self._index = 0
        self.ledger = Ledger()
        book = self._path.books[0]
        mid = midpoint(book)
        return observe(book, 0, 1.0, mid, self.config), {"mid": mid, "equity": 0.0, "inventory": 0}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict]:
        config = self.config
        t = self._index
        if t >= config.steps:
            raise gym.error.ResetNeeded("Call reset() before starting another episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Unknown action {action!r}")

        book = self._path.books[t]
        mid = midpoint(book)
        before = self.ledger.equity(mid)
        bid, ask = quotes(int(action), book, self.ledger.inventory, config)

        # Re-use the same uniform for every quote. Farther orders fill only on a
        # subset of the arrivals that would fill a quote at the best price.
        taker_buys = self._path.taker_buys[t]
        quote = ask if taker_buys else bid
        best = book.ask if taker_buys else book.bid
        quantity = 0
        if quote is not None:
            distance = abs(quote - best) / book.tick_size
            if self._path.uniforms[t] < config.arrival_rate * exp(-distance):
                quantity = -config.order_size if taker_buys else config.order_size
                self.ledger.fill(quantity, quote, config.fee)

        self._index += 1
        next_book = self._path.books[t + 1]
        next_mid = midpoint(next_book)
        inventory = self.ledger.inventory
        penalty = config.risk_penalty * inventory**2
        terminated = self._index == config.steps
        equity = self.ledger.equity(next_mid)
        info = {
            "inventory": inventory,  # After fills and before any settlement.
            "fees": self.ledger.fees,
            "fills": int(quantity != 0),
            "bid": book.bid,
            "ask": book.ask,
            "quote_bid": bid,
            "quote_ask": ask,
            "signed_quantity": quantity,
            "fill_price": quote if quantity else None,
            "penalty": penalty,
            "mid": next_mid,
        }
        if terminated:
            info["outcome"] = self._path.outcome
            equity = self.ledger.settle(self._path.outcome)
        info["equity"] = equity
        reward = equity - before - penalty
        time_left = (config.steps - self._index) / config.steps
        obs = observe(next_book, self.ledger.inventory, time_left, mid, config)
        return obs, reward, terminated, False, info
