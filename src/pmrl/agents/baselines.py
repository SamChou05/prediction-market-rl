"""Simple controls. Each policy sees exactly what the learner sees."""

from dataclasses import dataclass

import numpy as np

from pmrl.spec import Action, Observation, Policy


@dataclass(frozen=True)
class Constant:
    action: Action

    def act(self, observation: Observation) -> int:
        return int(self.action)


class Inventory:
    """Lean against a small position. Quote only to unwind big or late positions."""

    def act(self, observation: Observation) -> int:
        _, _, position, time_left, _, _ = observation
        if position == 0:
            return int(Action.JOIN)
        if abs(position) >= 0.5 or time_left <= 0.2:
            return int(Action.ASK if position > 0 else Action.BID)
        return int(Action.LEAN_SELL if position > 0 else Action.LEAN_BUY)


class Random:
    def __init__(self, seed: int):
        # A separate random stream avoids copying the simulator's first draws.
        self.seed = seed
        self.rng = np.random.default_rng([seed, 1])

    def for_episode(self, scenario: int):
        """Reproduce one evaluation scenario without replaying all earlier scenarios."""
        policy = Random(self.seed)
        policy.rng = np.random.default_rng([self.seed, 1, scenario])
        return policy

    def act(self, observation: Observation) -> int:
        return int(self.rng.integers(len(Action)))


def baseline(name: str, seed: int = 0) -> Policy:
    """Construct a fresh control. Recreate random with a given seed to replay it."""
    match name:
        case "idle":
            return Constant(Action.IDLE)
        case "fixed":
            return Constant(Action.JOIN)
        case "inventory":
            return Inventory()
        case "random":
            return Random(seed)
        case _:
            raise ValueError(f"Unknown baseline {name!r}. Choose idle, fixed, inventory or random.")
