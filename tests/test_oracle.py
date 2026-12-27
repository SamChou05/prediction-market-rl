from math import e, sqrt

import numpy as np
import pytest

from pmrl.evaluation import evaluate
from pmrl.oracle import BellmanOracle
from pmrl.spec import Action, MarketConfig


def test_one_step_fees_risk_and_no_fill_probability():
    config = MarketConfig(steps=1, volatility=0, fee=0.001, risk_penalty=0.0005, arrival_rate=0.65)
    policy = BellmanOracle(config)
    mean_edge = 0.8 * 0.01 + 0.2 * 0.02
    assert policy.value(0, 0) == 0
    assert policy.expected_reward == pytest.approx(0.65 * (mean_edge - 0.001 - 0.0005))
    obs = np.array([0.5, 0.02, 0, 1, 0, 0.5], dtype=np.float32)
    scores = policy.action_values(obs)
    assert scores[Action.IDLE] == 0
    assert scores[Action.JOIN] == pytest.approx(0.65 * 0.0085)
    assert scores[Action.BID] == pytest.approx(0.25 * 0.65 * 0.0085)
    assert scores[Action.ASK] == pytest.approx(0.75 * 0.65 * 0.0085)
    assert scores[Action.WIDE] == pytest.approx(0.65 / e * 0.0185)
    assert policy.act(obs) == Action.JOIN


def test_two_steps_choose_wide_to_preserve_future_inventory_capacity():
    config = MarketConfig(steps=2, max_inventory=1, volatility=0, arrival_rate=1, risk_penalty=0)
    policy = BellmanOracle(config)
    assert policy.value(1, 0) == pytest.approx(0.012)
    assert policy.value(1, 1) == pytest.approx(0.006)
    assert policy.value(1, -1) == pytest.approx(0.006)
    # A first fill costs 0.006 in future value. One tick back wins on tight books.
    expected = 0.012 + 0.8 * (0.02 - 0.006) / e + 0.2 * (0.02 - 0.006)
    assert policy.expected_reward == pytest.approx(expected)
    tight = np.array([0.5, 0.02, 0, 1, 0, 0], dtype=np.float32)
    assert policy.act(tight) == Action.WIDE
    assert policy.act(np.array([0.5, 0.04, 0, 1, 0, 0], dtype=np.float32)) == Action.JOIN
    tight[3] = 0.5
    assert policy.act(tight) == Action.JOIN


def test_visible_imbalance_changes_action_at_same_inventory():
    policy = BellmanOracle(
        MarketConfig(
            volatility=0, steps=2, max_inventory=2, risk_penalty=0.004, fee=0.009, arrival_rate=1
        )
    )
    obs = np.array([0.5, 0.02, 0.5, 0.5, 0.0, -0.5], dtype=np.float32)
    assert policy.act(obs) == Action.ASK
    obs[-1] = 0.5
    assert policy.act(obs) == Action.WIDE


def test_multiple_shares_at_limit_can_only_reduce_position():
    policy = BellmanOracle(
        MarketConfig(
            volatility=0, steps=2, max_inventory=3, order_size=2, risk_penalty=0.01, arrival_rate=1
        )
    )
    # A two-share sale clears the position. With no sale the full penalty remains.
    obs = np.array([0.5, 0.02, 2 / 3, 0.5, 0, 0.5], dtype=np.float32)
    scores = policy.action_values(obs)
    assert scores[Action.BID] == scores[Action.IDLE] == -0.04
    assert scores[Action.JOIN] == pytest.approx(0.75 * 0.02 - 0.25 * 0.04)
    assert policy.value(1, 2) == pytest.approx(0.5 * 2 * 0.012 - 0.5 * 0.04)
    with pytest.raises(ValueError):
        policy.value(1, 3)


def test_zero_arrivals_leave_inventory_and_its_cost_unchanged():
    policy = BellmanOracle(MarketConfig(steps=5, volatility=0, arrival_rate=0, risk_penalty=0.0005))
    assert policy.expected_reward == 0
    assert policy.value(5, -2) == pytest.approx(-5 * 0.0005 * 4)


@pytest.mark.parametrize(
    "config",
    [
        MarketConfig(),
        MarketConfig(volatility=0, initial_probability=0.4),
        MarketConfig(volatility=0, tick_size=0.005),
    ],
)
def test_reject_different_transition_laws(config):
    with pytest.raises(ValueError, match="requires"):
        BellmanOracle(config)


def test_reject_incompatible_observations():
    policy = BellmanOracle(MarketConfig(steps=3, volatility=0))
    with pytest.raises(ValueError, match="midpoint"):
        policy.act(np.array([0.45, 0.02, 0, 1, 0, 0], dtype=np.float32))
    with pytest.raises(ValueError, match="grid"):
        policy.act(np.array([0.5, 0.03, 0, 1, 0, 0], dtype=np.float32))
    with pytest.raises(ValueError, match="grid"):
        policy.act(np.array([0.5, 0.02, 0, 0, 0, 0], dtype=np.float32))


def test_monte_carlo_with_and_without_independent_settlement_noise():
    config = MarketConfig(volatility=0, steps=8, max_inventory=2, risk_penalty=0.004, fee=0.005)
    policy = BellmanOracle(config)
    episodes = evaluate({"oracle": policy}, config, range(2048))["oracle"]
    reward = np.array([episode.reward for episode in episodes])
    settlement = np.array([episode.settlement_change for episode in episodes])
    # E[settlement | trading history] = 0 exactly here. The second sample has
    # much lower variance and detects small errors in the Bellman recurrence.
    for sample in (reward, reward - settlement):
        standard_error = sample.std(ddof=1) / sqrt(len(sample))
        assert abs(sample.mean() - policy.expected_reward) < 5 * standard_error
