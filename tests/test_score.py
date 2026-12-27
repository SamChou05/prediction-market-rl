"""Exercise the study protocol with invented episodes and tiny untrained fixtures."""

import csv
import hashlib
import json
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from pmrl.agents import Model, deep
from pmrl.evaluation import Episode
from pmrl.spec import FEATURES, Action, MarketConfig


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("experiments.score")


def test_predeclared_phases(score):
    assert score.fit.SEEDS == (11, 29, 47, 71, 97)
    assert score.fit.ALGORITHMS == ("q", "dqn", "ppo")
    assert score.fit.BUDGETS == (8192, 131072, 1048576)
    assert score._PHASES == {
        "validation": (range(200000, 202000), {}),
        "default": (range(300000, 305000), {}),
        "selection": (range(400000, 402000), {"adverse_selection": 0.8}),
        "fee": (range(500000, 502000), {"fee": 0.005}),
        "news": (range(600000, 602000), {"volatility": 0.2}),
    }


@pytest.fixture
def tiny(score, monkeypatch):
    monkeypatch.setattr(score.fit, "ALGORITHMS", ("dqn",))
    monkeypatch.setattr(score.fit, "SEEDS", (11, 29))
    monkeypatch.setattr(score.fit, "BUDGETS", (128, 256))
    monkeypatch.setattr(
        score,
        "_PHASES",
        {
            name: (range(910000, 910003), overrides)
            for name, (_, overrides) in score._PHASES.items()
        },
    )
    return score


def _run(pnls, penalty=0, action=Action.JOIN):
    return [
        Episode(
            seed=100 + i,
            outcome=i,
            pnl=pnl,
            reward=pnl - penalty,
            penalty=penalty,
            fees=0,
            fills=1,
            max_drawdown=0,
            mean_abs_inventory=1,
            final_inventory=1,
            settlement_change=0,
            actions=tuple(60 if a == action else 0 for a in Action),
        )
        for i, pnl in enumerate(pnls)
    ]


@pytest.fixture
def data():
    return {
        "idle": _run([0, 0], action=Action.IDLE),
        "fixed": _run([1, 2]),
        "inventory": _run([1, 2], penalty=0.5),
        "random": _run([2, 0]),
        "dqn-256-11": _run([10, 0], penalty=2),
        "dqn-256-29": _run([-6, 6], action=Action.BID),
    }


def test_bootstrap_paired_scenario_means_but_keep_fit_tail_risk(tiny, data):
    result = tiny.aggregate(data, (256,))
    assert result["reference"] == "inventory"
    row = result["policies"]["dqn-256"]
    # Scenario means are 2 and 3 versus inventory's 1 and 2.
    assert row["delta_pnl"] == {"mean": 1, "ci95": [1, 1]}
    assert row["delta_reward"] == {"mean": 0.5, "ci95": [0.5, 0.5]}
    assert row["scenarios"] == 2 and row["episode_rows"] == 4
    assert row["worst_5pct_mean_pnl"] == -6
    assert row["fits"]["11"]["mean_pnl"] == 5
    assert row["fits"]["29"]["mean_pnl"] == 0
    assert row["fit_variation"]["pnl"]["sd"] == pytest.approx(5 / 2**0.5)
    assert row["action_fraction"]["join"] == row["action_fraction"]["bid"] == 0.5
    assert result["policies"]["inventory"]["delta_reward"]["mean"] == 0


def test_refuse_incomplete_or_unpaired_rows(tiny, data):
    with pytest.raises(ValueError, match="unique"):
        tiny.aggregate(data, (256, 256))
    with pytest.raises(ValueError, match="unexpected"):
        tiny.aggregate(data | {"copy": data["dqn-256-11"]}, (256,))
    with pytest.raises(ValueError, match="unique"):
        tiny.aggregate(data | {"inventory": [data["inventory"][0]] * 2}, (256,))
    data["dqn-256-29"][1] = replace(data["dqn-256-29"][1], outcome=0)
    with pytest.raises(ValueError, match="paired"):
        tiny.aggregate(data, (256,))
    del data["dqn-256-29"]
    with pytest.raises(ValueError, match="Missing"):
        tiny.aggregate(data, (256,))


@pytest.fixture
def files(tiny, tmp_path):
    for algorithm, budget, seed in tiny._jobs(tiny.fit.BUDGETS):
        metadata = {
            "format_version": 1,
            "features": list(FEATURES),
            "actions": [a.name for a in Action],
            "algorithm": algorithm,
            "requested_steps": budget,
            "actual_steps": budget,
            "seed": seed,
            "config": asdict(MarketConfig()),
            "versions": {},
            "hyperparameters": {
                "train_freq": 4,
                "policy_kwargs": {"net_arch": [64, 64]},
                "action_space_seed": seed + 3 * 2**32,
            },
        }
        weights = {k: np.zeros(shape, dtype=np.float32) for k, shape in deep.SHAPES.items()}
        Model(metadata, weights).save(tiny.fit.checkpoint(tmp_path, algorithm, budget, seed))
    return tmp_path


def test_auditable_outputs_with_fictional_checkpoints(tiny, files):
    argv = ["--root", str(files)]
    tiny.main(argv)
    for name in tiny._PHASES:
        folder = files / "scores" / name
        result = json.loads((folder / "summary.json").read_text())
        assert result["budgets"] == ([128, 256] if name == "validation" else [256])
        assert result["config"] == asdict(MarketConfig(**tiny._PHASES[name][1]))
        assert result["random_policy_seed"] == 314
        assert result["training_config"] == asdict(MarketConfig())
        assert result["dqn_action_seeds"]["11"] == 11 + 3 * 2**32
        assert result["first_scenario"] == 910000 and result["last_scenario"] == 910002
        for path, digest in result["sha256"]["models"].items():
            assert digest == hashlib.sha256((files / path).read_bytes()).hexdigest()
        data = (folder / "episodes.csv").read_bytes()
        assert result["sha256"]["episodes.csv"] == hashlib.sha256(data).hexdigest()
        rows = list(csv.DictReader(data.decode().splitlines()))
        assert len(rows) == 3 * (8 if name == "validation" else 6)
        fitted = next(r for r in rows if r["policy"] == "dqn-256-11")
        assert fitted["n_idle"] == "60"
        assert fitted["training_seed"] == "11" and fitted["seed"] == "910000"
    with pytest.raises(SystemExit, match="2"):
        tiny.main(argv + ["--phase", "fee"])


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "duplicate",
        "seed",
        "algorithm",
        "steps",
        "config",
        "stale",
        "wrong_stream",
        "versions",
    ],
)
def test_refuse_inconsistent_inputs_before_scoring(tiny, files, failure, capsys):
    path = tiny.fit.checkpoint(files, "dqn", 256, 29)
    raw = json.loads(path.read_text())
    metadata = raw["metadata"]
    if failure == "missing":
        path.unlink()
    elif failure == "duplicate":
        (path.parent / "copy.json").write_bytes(path.read_bytes())
    else:
        if failure == "seed":
            metadata["seed"] = 11
        elif failure == "algorithm":
            metadata["algorithm"] = "ppo"
            metadata["hyperparameters"]["n_steps"] = 128
        elif failure == "steps":
            metadata["actual_steps"] = 257
        elif failure == "config":
            metadata["config"]["fee"] = 0.01
        elif failure == "stale":
            del metadata["hyperparameters"]["action_space_seed"]
        elif failure == "wrong_stream":
            metadata["hyperparameters"]["action_space_seed"] = 29
        elif failure == "versions":
            metadata["versions"]["numpy"] = "different"
        path.write_text(json.dumps(raw))
    with pytest.raises(SystemExit, match="2"):
        tiny.main(["--root", str(files), "--phase", "default"])
    assert "Scoring" not in capsys.readouterr().out
    assert not (files / "scores").exists()


def test_refuse_replacement_weights_between_phases(tiny, files):
    argv = ["--root", str(files), "--phase"]
    tiny.main(argv + ["validation"])
    path = tiny.fit.checkpoint(files, "dqn", 256, 29)
    raw = json.loads(path.read_text())
    raw["weights"]["b3"][1] = 1
    path.write_text(json.dumps(raw))
    with pytest.raises(SystemExit, match="2"):
        tiny.main(argv + ["default"])
    assert not (files / "scores" / "default").exists()
