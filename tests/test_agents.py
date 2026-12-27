"""Controls for the controls, one hand-computable Bellman update and checkpoint tests."""

import json

import numpy as np
import pytest

from pmrl.agents import baseline, load, train
from pmrl.agents.model import MAX_BYTES
from pmrl.agents.tabular import TABLE_SHAPE, choose, discretize, train_q, update
from pmrl.env import MarketEnv
from pmrl.spec import Action, MarketConfig


def observation(position=0.0, time=1.0):
    return np.array([0.50, 0.02, position, time, 0.0, 0.0], dtype=np.float32)


def test_controls_are_seeded_and_reproducible():
    obs = observation()
    assert baseline("idle").act(obs) == Action.IDLE
    assert baseline("fixed").act(obs) == Action.JOIN
    first, second = baseline("random", 4), baseline("random", 4)
    draws = [first.act(obs) for _ in range(100)]
    assert draws == [second.act(obs) for _ in range(100)]
    assert set(draws) == set(Action)
    with pytest.raises(ValueError, match="baseline"):
        baseline("cheat")


@pytest.mark.parametrize(
    "position,time,expected",
    [
        (0, 0.1, Action.JOIN),
        (0.2, 0.75, Action.LEAN_SELL),
        (-0.2, 0.75, Action.LEAN_BUY),
        (0.2, 0.1, Action.ASK),
        (-0.2, 0.1, Action.BID),
        (0.6, 1.0, Action.ASK),
        (-0.6, 1.0, Action.BID),
    ],
)
def test_inventory_policy(position, time, expected):
    assert baseline("inventory").act(observation(position, time)) == expected


def test_discretize_observations():
    assert TABLE_SHAPE == (3, 2, 5, 3, 1, 3, len(Action))
    assert discretize(observation()) == (1, 0, 2, 2, 0, 1)
    assert discretize(observation(-1, 0)) == (1, 0, 0, 0, 0, 1)
    assert discretize(observation(1, 1)) == (1, 0, 4, 2, 0, 1)
    assert discretize(np.array([0.7, 0.03, 0.5, 0.1, -0.1, 0.2], np.float32)) == (2, 1, 4, 1, 0, 2)


@pytest.mark.parametrize("terminated,target", [(True, -0.1), (False, 0.8)])
def test_bellman_update(terminated, target):
    table = np.zeros(TABLE_SHAPE)
    before, after = discretize(observation()), discretize(observation(0.2))
    table[before][Action.JOIN] = 0.2
    table[after][Action.ASK] = 1.0
    error = update(
        table,
        before,
        Action.JOIN,
        -0.1,
        after,
        terminated=terminated,
        gamma=0.9,
        alpha=0.25,
    )
    assert error == pytest.approx(target - 0.2)
    assert table[before][Action.JOIN] == pytest.approx(0.2 + 0.25 * (target - 0.2))
    assert table[after][Action.ASK] == 1.0
    assert np.count_nonzero(table) == 2


def test_exploration_and_greedy_ties():
    values = np.zeros(len(Action))
    rng = np.random.default_rng(7)
    values[Action.WIDE] = 1.0
    assert {choose(values, 0, rng) for _ in range(50)} == {Action.WIDE}
    values[Action.ASK] = 1.0
    assert {choose(values, 0, rng) for _ in range(50)} == {Action.WIDE, Action.ASK}
    assert {choose(values, 1, rng) for _ in range(100)} == set(Action)


def test_learns_known_policy_in_a_one_step_problem():
    class Bandit:
        def reset(self, *, seed=None):
            return observation(), {}

        def step(self, action):
            return observation(), 1.0 if action == Action.WIDE else -1.0, True, False, {}

    table, _ = train_q(Bandit(), steps=500, seed=7)
    scores = table[discretize(observation())]
    assert scores.argmax() == Action.WIDE
    assert scores[Action.WIDE] == pytest.approx(1.0)
    assert (np.delete(scores, Action.WIDE) < 0).all()


@pytest.mark.parametrize(
    "algorithm,steps,seed",
    [("bad", 1, 0), ("q", 0, 0), ("q", 1.5, 0), ("q", 10, -1), ("q", 10, 2**32)],
)
def test_invalid_run(algorithm, steps, seed):
    with pytest.raises(ValueError):
        train(algorithm, MarketConfig(), steps=steps, seed=seed)


def test_q_roundtrip_and_determinism(tmp_path):
    config = MarketConfig(steps=8, fee=0.01)
    first = train("q", config, steps=257, seed=9)
    again = train("q", config, steps=257, seed=9)
    np.testing.assert_array_equal(first.weights["table"], again.weights["table"])
    assert np.count_nonzero(first.weights["table"]) > 0
    path = tmp_path / "models" / "q.json"
    first.save(path)
    saved = load(path)
    assert saved.metadata == first.metadata
    assert saved.metadata["actual_steps"] == 257
    assert saved.metadata["config"]["fee"] == 0.01
    np.testing.assert_array_equal(saved.weights["table"], first.weights["table"])
    obs, _ = MarketEnv(config).reset(seed=80)
    assert saved.act(obs) == first.act(obs)
    scores = saved.scores(obs)
    scores[:] = 100
    np.testing.assert_array_equal(saved.scores(obs), first.scores(obs))
    with pytest.raises(ValueError):
        saved.act(np.ones(5))
    with pytest.raises(ValueError):
        saved.act(np.full(6, np.nan))


def test_unchanged_on_failed_save(tmp_path):
    model = train("q", MarketConfig(), 1, 34)
    path = tmp_path / "q.json"
    model.save(path)
    initial = path.read_bytes()
    model.weights["table"].flat[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.save(path)
    assert path.read_bytes() == initial


def test_reject_invalid_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.json"
    train("q", MarketConfig(), 1, 8).save(path)
    original = path.read_text()
    for key, value in [
        ("format_version", -1),
        ("actions", ["BAD"]),
        ("features", []),
        ("hyperparameters", {}),
        ("algorithm", "bad"),
        ("config", {}),
        ("actual_steps", 0),
    ]:
        data = json.loads(original)
        data["metadata"][key] = value
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            load(path)
    for weights in [{"table": [0]}, {"table": ["bad"]}, {}, {"extra": 1}]:
        data = json.loads(original)
        data["weights"] = weights
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            load(path)
    for raw in (b"\x80\x04opaque", b"x" * (MAX_BYTES + 1), b"{}", b""):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            load(path)
