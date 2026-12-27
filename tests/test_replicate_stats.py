"""Audit replication summaries using only invented, paired episode records."""

import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from pmrl.evaluation import Episode, paired_delta
from pmrl.spec import Action

SCENARIOS = range(900, 905)


@pytest.fixture
def stats(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("experiments.replicate_stats")


def _run(offset, penalty, *, idle=False):
    rows = []
    for index, scenario in enumerate(SCENARIOS):
        pnl = 0 if idle else index + 1 + offset
        action = Action.IDLE if idle else Action.JOIN
        rows.append(
            Episode(
                seed=scenario,
                outcome=index % 2,
                pnl=pnl,
                reward=pnl - penalty,
                penalty=penalty,
                fees=0,
                fills=0 if idle else 3,
                max_drawdown=0,
                mean_abs_inventory=0 if idle else 1,
                final_inventory=0 if idle else -2,
                settlement_change=0,
                actions=tuple(60 if a == action else 0 for a in Action),
            )
        )
    return rows


@pytest.fixture
def panel():
    data = {"idle": _run(0, 0, idle=True), "inventory": _run(0, 0.25)}
    for seed, offset in zip(range(101, 113), range(-110, 111, 20), strict=True):
        data[f"binary-{seed}"] = _run(offset, 0.5)
        data[f"innovation-{seed}"] = _run(offset + 2, 1.0)
    return data


def test_pooled_tail_individual_fits_and_equal_weights(stats, panel):
    result = stats.aggregate(panel, SCENARIOS)
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["bootstrap"] == {"seed": 8441, "resamples": 2000}
    assert result["training_seeds"] == list(range(101, 113))
    assert result["scenarios"] == 5
    policies = result["policies"]
    assert set(policies) == {"idle", "inventory", "innovation", "binary"}
    assert policies["idle"]["episodes"] == 5 and policies["idle"]["mean_fills"] == 0
    row = policies["innovation"]
    assert row["episodes"] == 60 and len(row["fits"]) == 12
    assert row["mean_pnl"] == 5 and row["mean_reward"] == 4
    assert row["mean_fills"] == 3 and row["mean_abs_final_inventory"] == 2
    assert row["mean_penalty"] == 1
    # Worst three policy episodes are -107, -106 and -105, before pooling by scenario.
    assert row["worst_5pct_mean_pnl"] == -106
    assert row["fits"]["101"]["mean_pnl"] == -105
    assert row["fits"]["112"]["mean_pnl"] == 115


def test_training_variance_and_seed_pairing_are_distinct(stats, panel):
    contrasts = stats.aggregate(panel, SCENARIOS)["contrasts"]
    assert set(contrasts) == {"innovation-inventory", "innovation-binary", "binary-inventory"}
    primary = contrasts["innovation-inventory"]["reward"]
    assert primary["mean"] == 1.25
    # Seed effects cancel exactly when the fits are held fixed.
    assert primary["scenario_ci95"] == [1.25, 1.25]
    assert primary["joint_ci95"][0] < 0 < primary["joint_ci95"][1]
    assert primary["by_seed"]["101"] == -108.75
    assert primary["by_seed"]["112"] == 111.25
    assert contrasts["binary-inventory"]["reward"]["mean"] == -0.25
    assert contrasts["binary-inventory"]["pnl"]["mean"] == 0
    # The large offset is shared by both policies within a fit. A bootstrap
    # that independently drew binary and innovation seeds would miss this.
    for metric, expected in (("reward", 1.5), ("pnl", 2)):
        row = contrasts["innovation-binary"][metric]
        assert row["mean"] == expected
        assert row["joint_ci95"] == row["scenario_ci95"] == [expected, expected]


def test_batched_counts_equal_explicit_cartesian_products(stats, monkeypatch):
    # Tiny fixture with interactions across both axes. Explicitly construct
    # each sampled panel as a reference, independent of the weighting code.
    panel = np.random.default_rng(17).normal(size=(7, 4, 3, 2))
    n = 111
    rng = np.random.default_rng(8441)
    markets = rng.integers(7, size=(n, 7))
    fits = rng.integers(4, size=(n, 4))
    conditional = [panel[m].mean(axis=(0, 1)) for m in markets]
    joint = [panel[np.ix_(m, f)].mean(axis=(0, 1)) for m, f in zip(markets, fits, strict=True)]
    for limit in (21, 250_000):
        monkeypatch.setattr(stats, "_MAX_DRAW_ENTRIES", limit)
        actual = stats._bootstrap(panel, seed=8441, resamples=n)
        for values, samples in zip(actual, [conditional, joint], strict=True):
            expected = np.quantile(samples, [0.025, 0.975], axis=0)
            np.testing.assert_allclose(values, expected, atol=1e-12)


def test_market_interval_matches_existing_paired_estimator(stats, panel):
    for i, seed in enumerate(stats.SEEDS):
        run = panel[f"innovation-{seed}"]
        for j, e in enumerate(run):
            x = (i + 1) * j
            run[j] = replace(e, pnl=e.pnl + x, reward=e.reward + x)
    report = stats.aggregate(panel, SCENARIOS)
    row = report["contrasts"]["innovation-inventory"]["reward"]
    reference = np.array([e.reward for e in panel["inventory"]])
    sample = np.array([[e.reward for e in panel[f"innovation-{s}"]] for s in stats.SEEDS])
    check = paired_delta(sample.mean(axis=0), reference, resamples=2000, seed=8441)
    assert row["mean"] == pytest.approx(check["mean"])
    assert row["scenario_ci95"] == pytest.approx(check["ci95"])


@pytest.mark.parametrize(
    "fault",
    ["missing", "extra", "reordered", "truncated", "wrong_outcome", "not_binary", "nan", "actions"],
)
def test_reject_incomplete_unpaired_or_malformed_runs(stats, panel, fault):
    run = panel["innovation-101"]
    if fault == "missing":
        del panel["binary-111"]
    elif fault == "extra":
        panel["extra"] = run
    elif fault == "reordered":
        run.reverse()
    elif fault == "truncated":
        run.pop()
    elif fault == "wrong_outcome":
        run[0] = replace(run[0], outcome=1)
    elif fault == "not_binary":
        for rows in panel.values():
            rows[0] = replace(rows[0], outcome=2)
    elif fault == "nan":
        run[0] = replace(run[0], reward=float("nan"))
    else:
        run[0] = replace(run[0], actions=(0,) * len(Action))
    with pytest.raises(ValueError):
        stats.aggregate(panel, SCENARIOS)


@pytest.mark.parametrize("wrong", [[], [900] * 5, range(901, 906), range(904, 899, -1)])
def test_expected_scenario_order_is_mandatory(stats, panel, wrong):
    with pytest.raises(ValueError):
        stats.aggregate(panel, wrong)
