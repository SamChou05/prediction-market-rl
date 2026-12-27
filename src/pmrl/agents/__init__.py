"""One interface for rule-based, tabular and neural market makers."""

from dataclasses import asdict
from importlib.metadata import version

import numpy as np

from pmrl.spec import FEATURES, Action, MarketConfig

from . import deep, tabular
from .baselines import baseline
from .model import FORMAT_VERSION, Model, load, validate_run

__all__ = ["Model", "baseline", "load", "train"]


def train(
    algorithm: str, config: MarketConfig, steps: int, seed: int, *, reward_mode: str = "binary"
) -> Model:
    """Train from scratch on a private simulator. Return a portable greedy policy."""
    from pmrl.rewards import training_env

    validate_run(algorithm, steps, seed)
    env = training_env(config, reward_mode)
    packages = ["numpy", "gymnasium"]
    try:
        if algorithm == "q":
            table, parameters = tabular.train_q(env, steps, seed)
            actual_steps = steps
            weights = {"table": table}
        else:
            learner, parameters = deep.train_sb3(env, algorithm, steps, seed)
            actual_steps = learner.num_timesteps
            packages.extend(["stable-baselines3", "torch"])
            weights = deep.export_weights(learner, algorithm)
    finally:
        env.close()

    metadata = {
        "format_version": FORMAT_VERSION,
        "algorithm": algorithm,
        "seed": seed,
        "requested_steps": steps,
        "actual_steps": actual_steps,
        "config": {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in asdict(config).items()
        },
        "hyperparameters": parameters,
        "versions": {name: version(name) for name in packages},
        "features": list(FEATURES),
        "actions": [a.name for a in Action],
    }
    if reward_mode != "binary":
        metadata["reward_mode"] = reward_mode
    return Model(metadata, weights)
