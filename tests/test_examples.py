from pathlib import Path

import pytest

from pmrl.agents import load
from pmrl.env import MarketEnv
from pmrl.evaluation import run_episode
from pmrl.spec import MarketConfig


@pytest.mark.parametrize("kind", ["q", "dqn", "ppo"])
def test_example_checkpoints_run_without_optional_training_dependencies(kind):
    root = Path(__file__).resolve().parents[1]
    model = load(root / "examples" / "policies" / f"{kind}.json")
    m = model.metadata
    assert (m["algorithm"], m["seed"], m["actual_steps"]) == (kind, 11, 1048576)
    assert m.get("reward_mode", "binary") == "binary"
    if kind == "dqn":
        assert m["hyperparameters"]["action_space_seed"] == 11 + 3 * 2**32
    with MarketEnv(MarketConfig(**m["config"])) as env:
        episode = run_episode(env, model, seed=1200000)
    assert episode.reward == pytest.approx(episode.pnl - episode.penalty)
