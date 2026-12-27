"""Optional Stable-Baselines3 training and a small NumPy inference path."""

from __future__ import annotations

import random
from contextlib import contextmanager
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from pmrl.spec import FEATURES, Action, Observation

if TYPE_CHECKING:
    from stable_baselines3 import DQN, PPO

HIDDEN = 64
SHAPES = {
    "w1": (HIDDEN, len(FEATURES)),
    "b1": (HIDDEN,),
    "w2": (HIDDEN, HIDDEN),
    "b2": (HIDDEN,),
    "w3": (len(Action), HIDDEN),
    "b3": (len(Action),),
}
Weights = dict[str, NDArray[np.float32]]


def forward(observation: Observation, weights: Weights, algorithm: str) -> NDArray[np.float32]:
    """Return one score per action. PPO's argmax is unchanged by softmax."""
    x = observation
    for layer in (1, 2):
        z = weights[f"w{layer}"] @ x + weights[f"b{layer}"]
        x = np.maximum(z, 0.0) if algorithm == "dqn" else np.tanh(z)
    return weights["w3"] @ x + weights["b3"]


def export_weights(learner: DQN | PPO, algorithm: str) -> Weights:
    """Keep the online Q-network or actor. No optimizer or pickled objects."""
    if algorithm == "dqn":
        layers = list(learner.policy.q_net.q_net)
    else:
        layers = [*learner.policy.mlp_extractor.policy_net, learner.policy.action_net]

    expected = "ReLU" if algorithm == "dqn" else "Tanh"
    if [type(layer).__name__ for layer in layers] != [
        "Linear",
        expected,
        "Linear",
        expected,
        "Linear",
    ]:
        raise ValueError("Unexpected policy network. Check the Stable-Baselines3 version.")
    weights = {}
    for number, layer in enumerate(layers[::2], start=1):
        weights[f"w{number}"] = layer.weight.detach().cpu().numpy().copy()
        weights[f"b{number}"] = layer.bias.detach().cpu().numpy().copy()
    return weights


@contextmanager
def _training_context(torch):
    """Confine the process-wide seeds and thread changes SB3 uses to a training run."""
    py_state, numpy_state = random.getstate(), np.random.get_state()
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            yield
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            random.setstate(py_state)
            np.random.set_state(numpy_state)


def train_sb3(env: gym.Env, algorithm: str, steps: int, seed: int) -> tuple[DQN | PPO, dict]:
    """Build a seeded CPU learner. SB3 completes the last rollout before returning."""
    try:
        import torch
        from stable_baselines3 import DQN, PPO
    except ImportError as exc:
        raise ImportError("Deep training requires 'uv sync --extra deep'.") from exc

    parameters = dict(
        gamma=0.99,
        learning_rate=0.0003,
        batch_size=64,
        policy_kwargs={"net_arch": [HIDDEN, HIDDEN]},
    )
    if algorithm == "dqn":
        cls = DQN
        parameters.update(
            buffer_size=50_000,
            learning_starts=min(256, steps // 10),
            train_freq=4,
            gradient_steps=1,
            target_update_interval=500,
            exploration_fraction=0.5,
            exploration_final_eps=0.05,
        )
    elif algorithm == "ppo":
        cls = PPO
        parameters.update(n_steps=128, n_epochs=5, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01)
    else:
        raise ValueError(f"Unknown deep algorithm {algorithm!r}")

    with _training_context(torch):
        learner = cls("MlpPolicy", env, device="cpu", seed=seed, **parameters)
        if algorithm == "dqn":
            # SB3 seeds the simulator and action space identically. Both use PCG64,
            # so the first outcome and random actions would share bits. Reserve
            # [seed, 3] for DQN actions alongside random [seed, 1] and Q [seed, 2].
            action_seed = seed + 3 * 2**32
            learner.action_space.seed(action_seed)
            parameters["action_space_seed"] = action_seed
        learner.learn(total_timesteps=steps)
    return learner, parameters
