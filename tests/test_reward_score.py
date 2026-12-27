"""Verify the reward study with invented paired episodes and constant-action Q-tables."""

import csv
import hashlib
import json
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from pmrl.agents import Model, tabular
from pmrl.evaluation import Episode
from pmrl.spec import FEATURES, Action, MarketConfig


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("experiments.reward_score")


def test_frozen_panel(runner):
    assert runner._SCENARIOS == range(700000, 702000)
    assert runner.REWARD_MODES == ("binary", "posterior", "innovation")
    assert runner._MAIN_BUDGET == 131072
    assert runner.fit.SEEDS == (11, 29, 47, 71, 97)


@pytest.fixture
def tiny(runner, monkeypatch):
    # Keep all five fits and use just three invented markets.
    monkeypatch.setattr(runner, "_SCENARIOS", range(933000, 933003))
    return runner


@pytest.fixture
def panel(tiny):
    results = {}
    for j, algorithm in enumerate(tiny.fit.ALGORITHMS):
        for i, seed in enumerate(tiny.fit.SEEDS, start=-2):
            for mode, gain, cost in [
                ("binary", 0, 0),
                ("posterior", 2 + 10 * i, 1),
                ("innovation", -1, 2),
            ]:
                rows = []
                for k, scenario in enumerate(tiny._SCENARIOS):
                    pnl = 100 * j + 2 * k + 1 + gain
                    rows.append(
                        Episode(
                            seed=scenario,
                            outcome=k % 2,
                            pnl=pnl,
                            reward=pnl - cost,
                            penalty=cost,
                            fees=0,
                            fills=2,
                            max_drawdown=0,
                            mean_abs_inventory=1,
                            final_inventory=0,
                            settlement_change=0,
                            actions=tuple(60 if a == Action.JOIN else 0 for a in Action),
                        )
                    )
                results[f"{mode}-{algorithm}-131072-{seed}"] = rows
    return results


def test_paired_deltas_use_matching_algorithm_and_fit(tiny, panel):
    report = tiny.aggregate(panel, 131072)
    assert report["reference"] == "binary"
    policies = report["policies"]
    assert len(policies) == 9
    for j, algo in enumerate(tiny.fit.ALGORITHMS):
        row = policies[f"{algo}-posterior"]
        assert row["scenarios"] == 3 and row["episode_rows"] == 15
        assert row["mean_pnl"] == 100 * j + 5
        assert row["worst_5pct_mean_pnl"] == 100 * j - 17
        # Huge opposing errors in individual fits cancel inside each scenario.
        assert row["delta_pnl"] == {"mean": 2, "ci95": [2, 2]}
        assert row["delta_reward"] == {"mean": 1, "ci95": [1, 1]}
        assert row["fits"]["11"]["delta_pnl"]["mean"] == -18
        assert row["fits"]["97"]["delta_pnl"]["mean"] == 22
        assert row["fits"]["11"]["worst_5pct_mean_pnl"] == 100 * j - 17
        assert row["fit_variation"]["delta_pnl"]["sd"] == pytest.approx(250**0.5)
        assert policies[f"{algo}-binary"]["delta_pnl"]["mean"] == 0
        assert policies[f"{algo}-innovation"]["delta_reward"]["mean"] == -3


@pytest.mark.parametrize("bad", ["seed", "outcome", "missing", "duplicated", "budget"])
def test_reject_unmatched_panel(tiny, panel, bad):
    rows = panel["innovation-ppo-131072-47"]
    if bad == "seed":
        rows.reverse()
    elif bad == "outcome":
        rows[0] = replace(rows[0], outcome=1)
    elif bad == "missing":
        del panel["posterior-q-131072-11"]
    elif bad == "duplicated":
        panel["extra"] = rows
    with pytest.raises(ValueError):
        tiny.aggregate(panel, 8192 if bad == "budget" else 131072)


@pytest.fixture
def files(tiny, tmp_path, monkeypatch):
    root, out = tmp_path / "primary", tmp_path / "treatments"
    monkeypatch.setattr(tiny.fit, "ALGORITHMS", ("q",))
    table = np.zeros(tabular.TABLE_SHAPE)
    table[..., Action.JOIN] = 1
    for mode in tiny.REWARD_MODES:
        source = root if mode == "binary" else out / mode
        for algorithm, budget, seed in tiny.score._jobs(tiny.fit.BUDGETS):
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
                "hyperparameters": {"cuts": [list(c) for c in tabular.CUTS]},
            }
            if mode != "binary":
                metadata["reward_mode"] = mode
            path = tiny.fit.checkpoint(source, algorithm, budget, seed)
            Model(metadata, {"table": table}).save(path)
    return root, out


def test_binary_settlements_and_hashes_at_all_budgets(tiny, files):
    root, out = files
    args = ["--root", str(root), "--out", str(out)]
    tiny.main(args)
    for budget in tiny.fit.BUDGETS:
        folder = out / "scores" / str(budget)
        report = json.loads((folder / "summary.json").read_text())
        assert report["main_comparison"] == (budget == 131072)
        assert report["training_steps"] == budget
        assert report["training_seeds"] == list(tiny.fit.SEEDS)
        assert report["evaluation_reward"] == "binary"
        for mode, manifest in report["sha256"]["models"].items():
            source = root if mode == "binary" else out / mode
            assert len(manifest) == 5
            for path, digest in manifest.items():
                assert hashlib.sha256((source / path).read_bytes()).hexdigest() == digest
            assert report["policies"][f"q-{mode}"]["delta_reward"]["mean"] == 0
        data = (folder / "episodes.csv").read_bytes()
        assert hashlib.sha256(data).hexdigest() == report["sha256"]["episodes.csv"]
        rows = list(csv.DictReader(data.decode().splitlines()))
        assert len(rows) == 3 * 5 * 3
        for scenario in tiny._SCENARIOS:
            group = [row for row in rows if int(row["seed"]) == scenario]
            assert {r["reward_mode"] for r in group} == set(tiny.REWARD_MODES)
            assert {int(r["training_seed"]) for r in group} == set(tiny.fit.SEEDS)
            assert {int(r["training_steps"]) for r in group} == {budget}
            # All fixtures take identical actions. Mode must never affect evaluation.
            assert {r["n_join"] for r in group} == {"60"}
            assert len({(r["outcome"], r["reward"], r["pnl"]) for r in group}) == 1
            assert float(group[0]["pnl"]) == pytest.approx(
                float(group[0]["reward"]) + float(group[0]["penalty"])
            )
        assert any(float(r["settlement_change"]) != 0 for r in rows)
    with pytest.raises(SystemExit, match="2"):
        tiny.main(args + ["--budget", "131072"])


def test_single_budget_reads_only_requested_checkpoints(tiny, files):
    root, out = files
    tiny.fit.checkpoint(root, "q", 8192, 11).unlink()
    tiny.main(["--root", str(root), "--out", str(out), "--budget", "131072"])
    assert [p.name for p in (out / "scores").iterdir()] == ["131072"]


@pytest.mark.parametrize("problem", ["wrong_mode", "missing", "settings"])
def test_reject_mislabeled_or_missing_training_inputs(tiny, files, problem):
    root, out = files
    for seed in tiny.fit.SEEDS:
        path = tiny.fit.checkpoint(out / "posterior", "q", 131072, seed)
        raw = json.loads(path.read_text())
        if problem == "missing":
            path.unlink()
            break
        if problem == "wrong_mode":
            raw["metadata"]["reward_mode"] = "innovation"
        else:
            raw["metadata"]["hyperparameters"]["gamma"] = 0.1
        path.write_text(json.dumps(raw))
    with pytest.raises((ValueError, FileNotFoundError)):
        tiny.run(root, out, 131072)
    assert not (out / "scores").exists()
