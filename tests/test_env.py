import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from pmrl.env import MarketEnv
from pmrl.spec import Action, MarketConfig


def test_gym_contract_and_episode_boundaries():
    check_env(MarketEnv(), skip_render_check=True)
    env = MarketEnv(MarketConfig(steps=1))
    with pytest.raises(gym.error.ResetNeeded):
        env.step(Action.JOIN)
    obs, info = env.reset(seed=9)
    assert env.observation_space.contains(obs)
    assert obs[3] == 1 and obs[4] == 0 and "outcome" not in info
    with pytest.raises(ValueError):
        env.step(99)
    obs, reward, terminated, truncated, info = env.step(Action.IDLE)
    assert terminated and not truncated and obs[3] == 0
    assert reward == 0 and info["outcome"] in (0, 1)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(Action.JOIN)


def test_reset_seed_replays_and_unseeded_reset_advances_stream():
    env = MarketEnv(MarketConfig(steps=8))

    def run(seed=None):
        env.reset(seed=seed)
        return [env.step(Action.JOIN)[-1] for _ in range(env.config.steps)]

    first, second = run(7), run()
    assert first != second
    assert first == run(7)
    assert second == run()


def test_paired_paths_and_nested_fill_events():
    config = MarketConfig(steps=120, max_inventory=120)
    join, wide = MarketEnv(config), MarketEnv(config)
    for env in (join, wide):
        env.reset(seed=11)
    join_fills = wide_fills = 0
    for _ in range(config.steps):
        a, _, _, _, left = join.step(Action.JOIN)
        b, _, _, _, right = wide.step(Action.WIDE)
        # Inventory is the only policy-dependent observation feature.
        np.testing.assert_array_equal(np.delete(a, 2), np.delete(b, 2))
        assert right.get("outcome") == left.get("outcome")
        join_fills += left["fills"]
        wide_fills += right["fills"]
        if right["fills"]:
            assert left["signed_quantity"] == right["signed_quantity"]
            advantage = left["signed_quantity"] * (left["fill_price"] - right["fill_price"])
            assert advantage == pytest.approx(config.tick_size)
    assert 0 < wide_fills < join_fills < config.steps


def test_fully_informed_fills_are_adverse_to_maker():
    env = MarketEnv(MarketConfig(steps=80, max_inventory=80, arrival_rate=1, adverse_selection=1))
    _, info = env.reset(seed=15)
    markouts = []
    for _ in range(env.config.steps):
        before = info["mid"]
        *_, info = env.step(Action.JOIN)
        assert info["fills"] == 1
        markouts.append(info["signed_quantity"] * (info["mid"] - before))
    assert max(markouts) <= 1e-12  # Rounding the public price can leave it unchanged.
    assert sum(markouts) < 0


@pytest.mark.parametrize("action", [Action.BID, Action.ASK, Action.JOIN])
def test_accounting_reconstructs_every_reward_from_public_fills(action):
    config = MarketConfig(steps=40, arrival_rate=1, fee=0.002, order_size=2, max_inventory=5)
    env = MarketEnv(config)
    env.reset(seed=23)
    cash = fees = equity = rewards = penalties = 0.0
    inventory = 0
    for i in range(config.steps):
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert terminated == (i == config.steps - 1)
        assert not truncated and ("outcome" in info) == terminated
        q = info["signed_quantity"]
        if q:
            assert abs(q) == config.order_size
            inventory += q
            fees += abs(q) * config.fee
            cash -= q * info["fill_price"]
        else:
            assert info["fill_price"] is None
        assert info["inventory"] == inventory and abs(inventory) <= config.max_inventory
        assert info["fees"] == pytest.approx(fees)
        mark = info["outcome"] if terminated else info["mid"]
        after = cash - fees + inventory * mark
        penalty = config.risk_penalty * inventory**2
        assert info["equity"] == pytest.approx(after)
        assert info["penalty"] == pytest.approx(penalty)
        assert reward == pytest.approx(after - equity - penalty)
        equity = after
        rewards += reward
        penalties += penalty
    if action != Action.JOIN:
        assert abs(inventory) == 4  # The next two-share order would breach the cap.
    assert obs[2] == env.ledger.inventory == 0
    assert rewards + penalties == pytest.approx(env.ledger.cash)
    assert env.ledger.cash == pytest.approx(equity)


@pytest.mark.parametrize("p", [0.0001, 0.5, 0.9999])
def test_extreme_posteriors_and_no_arrivals(p):
    config = MarketConfig(initial_probability=p, volatility=50.0, arrival_rate=0.0)
    env = MarketEnv(config)
    env.reset(seed=22)
    for _ in range(config.steps):
        obs, reward, _, _, info = env.step(Action.JOIN)
        assert env.observation_space.contains(obs)
        assert 0 < obs[0] < 1
        assert reward == info["fills"] == info["equity"] == 0
