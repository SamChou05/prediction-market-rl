"""A small Q-table. Read train_q from top to bottom to see the full learning loop."""

from bisect import bisect_right

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from pmrl.spec import Action, Observation

# Cut points in FEATURES order. At a cut, use the bin to its right.
CUTS = (
    (0.3, 0.7),  # mid
    (0.03,),  # spread
    (-0.5, -1e-7, 1e-7, 0.5),  # normalized inventory, including a flat bin
    (0.1, 0.4),  # fraction of the session left
    (),  # pool all last price changes
    (-0.2, 0.2),  # depth imbalance
)
TABLE_SHAPE = tuple(len(cuts) + 1 for cuts in CUTS) + (len(Action),)
State = tuple[int, ...]
Table = NDArray[np.float64]


def discretize(observation: Observation) -> State:
    """Map the continuous observation to one multi-dimensional table index."""
    return tuple(bisect_right(cuts, x) for cuts, x in zip(CUTS, observation, strict=True))


def choose(values: Table, epsilon: float, rng: np.random.Generator) -> int:
    """Explore uniformly with probability epsilon. Break greedy ties at random."""
    if rng.random() < epsilon:
        return int(rng.integers(len(Action)))
    best = np.flatnonzero(values == values.max())
    return int(best[0] if len(best) == 1 else rng.choice(best))


def update(
    table: Table,
    state: State,
    action: int,
    reward: float,
    next_state: State,
    *,
    terminated: bool,
    alpha: float,
    gamma: float,
) -> float:
    """Take one Q-learning step in place and return the temporal difference error."""
    target = reward
    if not terminated:
        target += gamma * table[next_state].max()
    index = (*state, action)
    error = target - table[index]
    table[index] += alpha * error
    return float(error)


def train_q(
    env: gym.Env,
    steps: int,
    seed: int,
    *,
    gamma: float = 0.99,
    alpha: float = 0.08,
    epsilon_start: float = 0.6,
    epsilon_end: float = 0.05,
    decay_fraction: float = 0.8,
) -> tuple[Table, dict]:
    """Train for an exact number of transitions, carrying the market RNG across resets."""
    table = np.zeros(TABLE_SHAPE, dtype=np.float64)
    rng = np.random.default_rng([seed, 2])
    observation, _ = env.reset(seed=seed)
    state = discretize(observation)

    for step in range(steps):
        progress = min(1.0, step / max(1.0, decay_fraction * steps))
        epsilon = epsilon_start + progress * (epsilon_end - epsilon_start)
        action = choose(table[state], epsilon, rng)
        observation, reward, terminated, truncated, _ = env.step(action)
        next_state = discretize(observation)
        update(
            table,
            state,
            action,
            float(reward),
            next_state,
            terminated=terminated,
            alpha=alpha,
            gamma=gamma,
        )
        # A truncated trajectory still has a continuation value. Settlement has none.
        if (terminated or truncated) and step + 1 < steps:
            observation, _ = env.reset()
            next_state = discretize(observation)
        state = next_state

    return table, {
        "gamma": gamma,
        "alpha": alpha,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "decay_fraction": decay_fraction,
        "cuts": [list(cuts) for cuts in CUTS],
    }
