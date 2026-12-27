import json
from dataclasses import asdict

import numpy as np
import pytest

from pmrl.agents import Model, baseline, train
from pmrl.agents.deep import SHAPES
from pmrl.evaluation import evaluate
from pmrl.inspector import build_episode
from pmrl.spec import FEATURES, Action, MarketConfig


def test_baselines_only_and_json_round_trip():
    config = MarketConfig(steps=8, order_size=np.int64(2), fee=0.001)
    data = build_episode(config, seed=32)
    assert data == json.loads(json.dumps(data, allow_nan=False))
    assert set(data["policies"]) == {"idle", "fixed", "inventory"}
    assert data["actions"] == [a.name.lower() for a in Action]
    for trace in data["policies"].values():
        assert trace["score_kind"] is None
        assert all(row["scores"] is None for row in trace["steps"])
    for row in data["policies"]["idle"]["steps"]:
        assert row["quote_bid"] is row["quote_ask"] is row["fill_price"] is None
        assert row["equity"] == row["inventory"] == row["cumulative_reward"] == 0


def test_same_market_paths_genuine_scores_and_evaluation_summaries():
    config = MarketConfig(steps=32, fee=0.002, arrival_rate=1, max_inventory=2)
    model = train("q", config, steps=512, seed=11)
    data = build_episode(config, 314, model)
    policies = {name: baseline(name) for name in ("idle", "fixed", "inventory")}
    policies["q"] = model
    evaluation = evaluate(policies, config, [314])
    assert set(data["policies"]) == set(evaluation)
    reference = data["policies"]["idle"]["steps"]
    for name, trace in data["policies"].items():
        summary = asdict(evaluation[name][0])
        summary["actions"] = list(summary["actions"])
        assert trace["summary"] == summary
        assert summary["outcome"] == data["outcome"]
        assert len(trace["steps"]) == config.steps
        for row, paired in zip(trace["steps"], reference, strict=True):
            for key in ("step", "bid", "ask", "mid", "outcome"):
                assert row[key] == paired[key]
            for key in FEATURES:
                if key != "inventory_fraction":
                    assert row["observation"][key] == paired["observation"][key]
    learned = data["policies"]["q"]
    assert learned["score_kind"] == "q"
    for row in learned["steps"]:
        state = np.array([row["observation"][key] for key in FEATURES], dtype=np.float32)
        assert row["scores"] == model.scores(state).tolist()
        assert row["action"] == data["actions"][np.argmax(row["scores"])]


def test_step_timing_capacity_and_terminal_settlement():
    config = MarketConfig(steps=25, max_inventory=1, arrival_rate=1.0, fee=0.003)
    trace = build_episode(config, 13)["policies"]["fixed"]
    previous = 0
    reward = penalty = 0.0
    for step, row in enumerate(trace["steps"]):
        assert row["step"] == step
        assert row["inventory_before"] == previous
        assert row["quote_bid"] == (row["bid"] if previous < 1 else None)
        assert row["quote_ask"] == (row["ask"] if previous > -1 else None)
        assert row["observation"]["mid"] == pytest.approx((row["bid"] + row["ask"]) / 2)
        quantity = row["signed_quantity"]
        assert row["inventory"] == previous + quantity
        if quantity:
            assert row["fill_price"] == (row["quote_bid"] if quantity > 0 else row["quote_ask"])
        else:
            assert row["fill_price"] is None
        previous = row["inventory"]
        reward += row["reward"]
        penalty += row["penalty"]
        assert row["cumulative_reward"] == reward
        assert row["cumulative_penalty"] == penalty
        assert row["equity"] == pytest.approx(reward + penalty)
        if step < config.steps - 1:
            assert row["outcome"] is None
            assert row["settlement_change"] == 0
            assert row["mid"] == pytest.approx(trace["steps"][step + 1]["observation"]["mid"])
    assert row["outcome"] == trace["summary"]["outcome"]
    assert row["settlement_change"] == row["inventory"] * (row["outcome"] - row["mid"])
    assert row["equity"] == trace["summary"]["pnl"]


@pytest.mark.parametrize(("algorithm", "kind"), [("dqn", "q"), ("ppo", "logits")])
def test_neural_scores_are_raw_and_in_action_order(algorithm, kind):
    weights = {name: np.zeros(shape, np.float32) for name, shape in SHAPES.items()}
    weights["b3"][:] = [-2, -1, 0, 4, 3, 2, 1]
    model = Model({"algorithm": algorithm, "seed": 11}, weights)
    data = build_episode(MarketConfig(steps=1), 12, model)
    trace = data["policies"][algorithm]
    assert trace["score_kind"] == kind
    assert trace["steps"][0]["scores"] == weights["b3"].tolist()
    assert trace["steps"][0]["action"] == "bid"
    json.dumps(data, allow_nan=False)


def test_seed_checks_match_evaluation():
    config = MarketConfig(steps=1)
    with pytest.raises(ValueError, match="training seed"):
        build_episode(config, 11, train("q", config, steps=1, seed=11))
    for bad_seed in (-1, 2**32):
        with pytest.raises(ValueError, match="seed"):
            build_episode(config, bad_seed)


def test_named_fits_reproduce_single_model_traces_and_keep_their_training_rewards():
    config = MarketConfig(steps=10)
    first = Model(
        {"algorithm": "ppo", "seed": 11, "actual_steps": 256},
        {k: np.zeros(shape, np.float32) for k, shape in SHAPES.items()},
    )
    second = Model(
        {**first.metadata, "reward_mode": "innovation", "seed": 19},
        {k: v.copy() for k, v in first.weights.items()},
    )
    second.weights["b3"][Action.JOIN] = 1
    models = {"09-baseline": first, "2": second}
    data = build_episode(config, 42, models=models)
    assert data["policy_order"] == ["idle", "fixed", "inventory", "09-baseline", "2"]
    for name, model in models.items():
        trace = data["policies"][name].copy()
        info = trace.pop("training")
        assert info == {
            "algorithm": "ppo",
            "reward_mode": model.metadata.get("reward_mode", "binary"),
            "seed": model.metadata["seed"],
            "steps": 256,
        }
        single = build_episode(config, 42, model=model)
        assert "policy_order" not in single
        assert trace == single["policies"]["ppo"]
        assert trace["summary"]["outcome"] == data["outcome"]
    assert data["policies"]["2"]["steps"][0]["action"] == "join"
    assert data["policies"]["09-baseline"]["steps"][0]["action"] == "idle"
    with pytest.raises(ValueError, match="either model or models"):
        build_episode(config, 42, first, models=models)
    for seed in (11, 19):
        with pytest.raises(ValueError, match="training seed"):
            build_episode(config, seed, models=models)


def test_model_labels_cannot_override_rules_or_embed_markup(tmp_path):
    from pmrl.page import export_episode

    config = MarketConfig(steps=1)
    model = Model(
        {"algorithm": "dqn", "seed": 11},
        {k: np.zeros(shape, np.float32) for k, shape in SHAPES.items()},
    )
    page = tmp_path / "policies.html"
    for bad in ("", "IDLE", "random", "constructor", "__proto__", "</script>", 'name"onclick='):
        with pytest.raises(ValueError):
            export_episode(page, config, 15, models={"ordinary": model, bad: model})
        assert not page.exists()
    # Even a Python caller that bypasses the checkpoint loader cannot close the data script.
    model.metadata["reward_mode"] = "</script><script>bad()</script>"
    export_episode(page, config, 15, models={"first": model, "second": model})
    raw = page.read_text()
    assert raw.count("</script>") == 2
    assert "<script>bad()" not in raw
    assert json.loads(raw.split('id="episode">', 1)[1].split("</script>", 1)[0])
