"""Training-only reward controls for the synthetic market. See docs/rewards.md."""

import gymnasium as gym

from pmrl.env import MarketEnv
from pmrl.spec import MarketConfig, Observation

REWARD_MODES = ("binary", "posterior", "innovation")


class _TrainingReward(gym.Wrapper[Observation, int, Observation, int]):
    """Change the training target while preserving observations and the cash ledger."""

    env: MarketEnv

    def __init__(self, env: MarketEnv, *, innovation: bool):
        super().__init__(env)
        self._innovation = innovation

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict]:
        t = self.env._index
        inventory_before = self.env.ledger.inventory
        obs, reward, terminated, truncated, info = self.env.step(action)
        p = self.env._path.posterior

        if terminated:
            # Settlement has zeroed the ledger's position. The step info still
            # records the signed exposure that actually received the payout.
            reward -= info["inventory"] * (info["outcome"] - p[t + 1])
        if self._innovation:
            # Only the old position predates this signal. New fills may be
            # informed, so their price move must stay in the training signal.
            reward -= inventory_before * (p[t + 1] - p[t])
        return obs, float(reward), terminated, truncated, info


def training_env(config: MarketConfig, reward_mode: str = "binary") -> gym.Env[Observation, int]:
    """Choose a training reward. Evaluation always uses the raw MarketEnv."""
    if reward_mode not in REWARD_MODES:
        raise ValueError(f"Unknown reward mode {reward_mode!r}. Choose one of {REWARD_MODES}.")
    env = MarketEnv(config)
    if reward_mode == "binary":
        return env
    return _TrainingReward(env, innovation=reward_mode == "innovation")
