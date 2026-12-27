"""Offline replication integration checks with tiny invented PPO stand-ins."""

import csv
import json
from dataclasses import asdict
from importlib import import_module
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from pmrl.spec import Action, MarketConfig


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("experiments.replicate_score")


def test_replication_settings(runner):
    assert runner._DEFAULT == range(800000, 810000)
    assert runner._MATCHED == range(800000, 802500)
    assert runner.replicate_fit.SEEDS == tuple(range(101, 113))
    assert runner.replicate_fit.BUDGET == 1048576
    assert runner.replicate_fit.MODES == ("binary", "innovation")
    assert runner._SETTINGS["combined"] == {
        "adverse_selection": 0.80,
        "fee": 0.005,
        "volatility": 0.20,
    }
    for phase in ("selection", "fee", "news"):
        assert len(runner._SETTINGS[phase]) == 1
        assert runner._SETTINGS[phase].items() <= runner._SETTINGS["combined"].items()


@pytest.fixture
def panel(tmp_path, runner, monkeypatch):
    monkeypatch.setattr(runner, "_DEFAULT", range(930000, 930003))
    monkeypatch.setattr(runner, "_MATCHED", range(930000, 930002))
    job = runner.replicate_fit
    for mode, seed in product(job.MODES, job.SEEDS):
        path = runner.fit.checkpoint(tmp_path / mode, "ppo", job.BUDGET, seed)
        path.parent.mkdir(exist_ok=True, parents=True)
        metadata = {
            "algorithm": "ppo",
            "seed": seed,
            "actual_steps": job.BUDGET,
            "requested_steps": job.BUDGET,
            "config": asdict(MarketConfig()),
            "hyperparameters": {},
            "versions": {},
        }
        if mode == "innovation":
            metadata["reward_mode"] = mode
        path.write_text(json.dumps(metadata))

    def load(path):
        meta = json.loads(path.read_text())
        action = Action.JOIN if "reward_mode" in meta else Action.ASK
        return SimpleNamespace(metadata=meta, act=lambda obs: action)

    monkeypatch.setattr(runner, "load", load)
    return tmp_path


def test_score_saves_paired_subset_and_protects_existing_results(panel, runner):
    runner.run(panel, "default")
    runner.run(panel, "fee")
    saved = panel / "scores"
    base = json.loads((saved / "default/summary.json").read_text())
    paid = json.loads((saved / "fee/summary.json").read_text())
    assert base["evaluation_reward"] == paid["evaluation_reward"] == "binary"
    assert base["scenarios"] == 3 and base["matched_subset"]["scenarios"] == paid["scenarios"] == 2
    assert len(base["sha256"]["models"]) == 24
    assert base["sha256"]["models"] == paid["sha256"]["models"]
    assert base["sha256"]["episodes.csv"] == runner.score._sha256(saved / "default/episodes.csv")
    for name, row in paid["policies"].items():
        subset = base["matched_subset"]["policies"][name]
        assert row["mean_fills"] == subset["mean_fills"]
        assert row["mean_pnl"] == pytest.approx(subset["mean_pnl"] - 0.005 * row["mean_fills"])
    with (saved / "fee/episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 52
    assert {r["seed"] for r in rows} == {"930000", "930001"}
    with pytest.raises(FileExistsError):
        runner.run(panel, "default")
    path = next((panel / "binary/models").glob("*.json"))
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="changed between scores"):
        runner.run(panel, "news")
    assert not (saved / "news").exists()


@pytest.mark.parametrize("case", ["mode", "seed", "hyperparameters", "extra"])
def test_reject_invalid_checkpoints(panel, runner, case):
    path = next((panel / "innovation/models").glob("*.json"))
    row = json.loads(path.read_text())
    if case == "mode":
        row.pop("reward_mode")
    elif case == "seed":
        row["seed"] = 11
    elif case == "hyperparameters":
        row["hyperparameters"] = {"lr": 1}
    else:
        path = path.with_name("extra.json")
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        runner._models(panel)
