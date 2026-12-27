"""Compare the NumPy deployment path to Stable-Baselines3 on held-out observations."""

import random

import numpy as np
import pytest

from pmrl.agents import deep, load, train
from pmrl.env import MarketEnv
from pmrl.spec import MarketConfig

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")


@pytest.mark.parametrize("algorithm,budget", [("dqn", 132), ("ppo", 256)])
def test_numpy_matches_sb3(monkeypatch, algorithm, budget, tmp_path):
    original = deep.train_sb3
    captured = {}

    def record_learner(*args, **kwargs):
        learner, params = original(*args, **kwargs)
        captured["learner"] = learner
        return learner, params

    monkeypatch.setattr(deep, "train_sb3", record_learner)
    model = train(algorithm, MarketConfig(steps=10), steps=129, seed=77)
    path = tmp_path / "model.json"
    model.save(path)
    saved = load(path)
    assert saved.metadata == model.metadata
    assert saved.metadata["actual_steps"] == budget
    assert saved.metadata["requested_steps"] == 129
    params = saved.metadata["hyperparameters"]
    if algorithm == "dqn":
        assert params["action_space_seed"] == 77 + 3 * 2**32
    else:
        assert "action_space_seed" not in params

    env = MarketEnv()
    env.observation_space.seed(456)
    observations = np.stack([env.observation_space.sample() for _ in range(50)])
    learner = captured["learner"]
    expected_actions, _ = learner.predict(observations, deterministic=True)
    with torch.no_grad():
        x = torch.as_tensor(observations)
        if algorithm == "dqn":
            expected_scores = learner.policy.q_net(x)
        else:
            policy = learner.policy
            expected_scores = policy.action_net(policy.mlp_extractor.forward_actor(x))

    scores = np.stack([saved.scores(obs) for obs in observations])
    np.testing.assert_array_equal(scores, np.stack([model.scores(obs) for obs in observations]))
    np.testing.assert_allclose(scores, expected_scores.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal([saved.act(obs) for obs in observations], expected_actions)


@pytest.mark.parametrize("algorithm", ["dqn", "ppo"])
def test_repeatable_cpu_training_and_no_rng_leaks(algorithm):
    config = MarketConfig(steps=8)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    threads = torch.get_num_threads()
    first = train(algorithm, config, steps=128, seed=92)
    second = train(algorithm, config, steps=128, seed=92)
    for key in first.weights:
        np.testing.assert_array_equal(first.weights[key], second.weights[key])
    assert random.getstate() == python_state
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert torch.get_num_threads() == threads


def test_reject_mislabeled_neural_network(tmp_path):
    # DQN and PPO matrices have identical dimensions but different activations.
    model = train("dqn", MarketConfig(), steps=32, seed=43)
    model.metadata["algorithm"] = "ppo"
    with pytest.raises(ValueError, match="architecture or algorithm"):
        model.save(tmp_path / "mislabeled.json")


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_dqn_exploration_has_its_own_stream(monkeypatch, seed):
    # Observe the draws SB3 actually makes, including the initial random actions.
    env = MarketEnv(MarketConfig(steps=16))
    monkeypatch.setattr("pmrl.rewards.MarketEnv", lambda config: env)
    sample, reset = env.action_space.sample, env.reset
    draws, reset_seeds = [], []

    def record_action():
        action = sample()
        draws.append(action)
        return action

    def record_reset(*, seed=None, options=None):
        reset_seeds.append(seed)
        return reset(seed=seed, options=options)

    monkeypatch.setattr(env.action_space, "sample", record_action)
    monkeypatch.setattr(env, "reset", record_reset)
    model = train("dqn", env.config, steps=128, seed=seed)
    params = model.metadata["hyperparameters"]
    assert reset_seeds[0] == seed
    assert all(s is None for s in reset_seeds[1:])
    assert len(draws) >= params["learning_starts"] > 1
    expected = np.random.default_rng([seed, 3]).integers(env.action_space.n, size=len(draws))
    np.testing.assert_array_equal(draws, expected)
    assert params["action_space_seed"] == seed + 3 * 2**32
