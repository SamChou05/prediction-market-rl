from math import exp, log, sqrt
from statistics import NormalDist

import numpy as np
import pytest

from pmrl.env import MarketEnv
from pmrl.rewards import training_env
from pmrl.spec import Action, MarketConfig


def test_factory_defaults_to_binary_and_rejects_unknown_modes():
    config = MarketConfig()
    assert type(training_env(config)) is MarketEnv
    assert type(training_env(config, "binary")) is MarketEnv
    with pytest.raises(ValueError, match="reward mode"):
        training_env(config, "unknown")


def test_binary_path_and_random_stream_match_original_simulator():
    # Recorded before retaining the unrounded probabilities in _Path.
    env = training_env(MarketConfig(steps=4))
    for seed, mids, quantities, outcome in [
        (2, [0.49, 0.48, 0.42, 0.47], [0, -1, 0, 1], 1),
        (None, [0.46, 0.42, 0.44, 0.44], [0, -1, 0, 0], 0),
    ]:
        env.reset(seed=seed)
        steps = [env.step(Action.JOIN)[-1] for _ in range(4)]
        assert [row["mid"] for row in steps] == pytest.approx(mids)
        assert [row["signed_quantity"] for row in steps] == quantities
        assert steps[-1]["outcome"] == outcome


@pytest.mark.parametrize("mode", ["posterior", "innovation"])
def test_public_observations_info_and_ledger_are_unchanged(mode):
    config = MarketConfig(steps=12, order_size=2, fee=0.003)
    with MarketEnv(config) as raw, training_env(config, mode) as adjusted:
        for seed in (31, None):
            left, left_info = raw.reset(seed=seed)
            right, right_info = adjusted.reset(seed=seed)
            np.testing.assert_array_equal(left, right)
            assert left_info == right_info
            for t in range(config.steps):
                action = t % len(Action)
                left, _, done, truncated, left_info = raw.step(action)
                right, _, ended, cut, right_info = adjusted.step(action)
                np.testing.assert_array_equal(left, right)
                assert (done, truncated, left_info) == (ended, cut, right_info)
                assert raw.ledger == adjusted.unwrapped.ledger
                assert "posterior" not in right_info
                assert ("outcome" in right_info) == ended


def test_off_grid_probability_stays_distinct_from_displayed_mid():
    config = MarketConfig(steps=1, initial_probability=0.533, volatility=0, arrival_rate=1)
    for mode in ("posterior", "innovation"):
        env = training_env(config, mode)
        env.reset(seed=8)
        _, reward, _, _, info = env.step(Action.JOIN)
        assert info["mid"] == pytest.approx(0.53)
        assert abs(info["inventory"]) == 1
        assert env.unwrapped.ledger.inventory == 0
        assert reward == pytest.approx(
            info["inventory"] * (0.533 - info["fill_price"]) - info["penalty"]
        )


@pytest.mark.parametrize("seed", [2, 19, 123])
def test_exact_step_and_discounted_return_identities(seed):
    actions = [Action.JOIN, Action.IDLE, Action.JOIN, Action.IDLE, Action.JOIN]
    cfg = MarketConfig(
        steps=len(actions),
        order_size=2,
        max_inventory=6,
        arrival_rate=1,
        initial_probability=0.533,
        volatility=0.4,
        adverse_selection=0.8,
        risk_penalty=0.001,
        fee=0.002,
    )
    # Independently reconstruct each posterior using scalar Bayes updates. These
    # values are available only to the test and never supplied to a policy.
    rng = np.random.default_rng(seed)
    outcome = int(rng.random() < cfg.initial_probability)
    log_odds = log(cfg.initial_probability / (1 - cfg.initial_probability))
    p = [cfg.initial_probability]
    for z in rng.standard_normal(cfg.steps):
        log_odds += (outcome - 0.5) * cfg.volatility**2 + cfg.volatility * z
        p.append(1 / (1 + exp(-log_odds)))

    raw, posterior, innovation = [
        training_env(cfg, mode) for mode in ("binary", "posterior", "innovation")
    ]
    for env in (raw, posterior, innovation):
        env.reset(seed=seed)
    inventory = 0
    rounding = [0.0]
    gains, returns = [], []
    for t, action in enumerate(actions):
        _, binary, done, _, info = raw.step(action)
        adjusted = posterior.step(action)[1]
        controlled = innovation.step(action)[1]
        after = info["inventory"]
        correction = after * (outcome - p[t + 1]) if done else 0.0
        assert adjusted == pytest.approx(binary - correction, abs=1e-12)
        assert controlled == pytest.approx(adjusted - inventory * (p[t + 1] - p[t]), abs=1e-12)

        # Equivalently, score only the new fill against the next probability,
        # then include changes in the rounding error of the inventory mark.
        q = info["signed_quantity"]
        gain = q * (p[t + 1] - (info["fill_price"] or 0.0)) - abs(q) * cfg.fee - info["penalty"]
        rounding.append(0.0 if done else after * (info["mid"] - p[t + 1]))
        assert controlled == pytest.approx(gain + rounding[-1] - rounding[-2], abs=1e-12)
        gains.append(gain)
        returns.append(controlled)
        inventory = after

    assert info["outcome"] == outcome and inventory != 0
    for gamma in (1.0, 0.99, 0.5):
        weights = gamma ** np.arange(cfg.steps)
        residual = (1 - gamma) * np.dot(weights[:-1], rounding[1:-1])
        assert np.dot(weights, returns) == pytest.approx(np.dot(weights, gains) + residual)


def test_fully_informed_one_step_has_analytic_adverse_selection_loss():
    cfg = MarketConfig(
        steps=1,
        volatility=0.7,
        arrival_rate=1,
        adverse_selection=1,
        fee=0.001,
    )
    # With a flat start, Q = -sign(signal). P(signal points to the winning
    # outcome) = Phi(sigma / 2), while the average posted half-spread is 1.2c.
    loss = NormalDist().cdf(cfg.volatility / 2) - 0.5
    expected = 0.012 - cfg.fee - cfg.risk_penalty - loss
    env = training_env(cfg, "innovation")
    binary, controlled = [], []
    for seed in range(1536):
        env.reset(seed=seed)
        _, reward, _, _, info = env.step(Action.JOIN)
        binary.append(info["equity"] - info["penalty"])
        controlled.append(reward)
    for sample in (binary, controlled):
        se = np.std(sample, ddof=1) / sqrt(len(sample))
        assert abs(np.mean(sample) - expected) < 5 * se
