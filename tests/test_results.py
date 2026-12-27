"""Checks for accidentally mixed checkpoints, summaries or a stale figure."""

import hashlib
import json
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def metrics(phase):
    return json.loads((RESULTS / "metrics" / f"{phase}.json").read_text())


def test_checked_in_model_hashes_match_all_reports():
    hashes = metrics("default")["sha256"]["models"]
    assert len(hashes) == 15
    for algorithm in ("q", "ppo", "dqn"):
        file = ROOT / "examples" / "policies" / f"{algorithm}.json"
        assert (
            hashlib.sha256(file.read_bytes()).hexdigest()
            == hashes[f"models/{algorithm}-1048576-11.json"]
        )
    for phase in ("fee", "news", "selection", "archive"):
        assert metrics(phase)["sha256"]["models"] == hashes
    assert hashes.items() <= metrics("validation")["sha256"]["models"].items()


def test_rewards_and_chart_match_published_results():
    for phase in ("default", "fee", "news", "selection", "validation"):
        summary = metrics(phase)
        benchmark = summary["policies"]["inventory"]["mean_reward"]
        for row in summary["policies"].values():
            assert row["mean_reward"] == pytest.approx(row["mean_pnl"] - row["mean_penalty"])
            assert row["delta_reward"]["mean"] == pytest.approx(row["mean_reward"] - benchmark)
            assert row["scenarios"] == 1 + summary["last_scenario"] - summary["first_scenario"]
    chart = run_path(str(ROOT / "experiments" / "figure.py"))["draw"]
    assert (RESULTS / "reward.svg").read_text() == chart(metrics("default"))


def test_archive_aggregation():
    rows = metrics("archive")
    assert rows["all"]["markets"] == sum(asset["markets"] for asset in rows["by_asset"].values())
    for name, row in rows["all"]["policies"].items():
        assert row["mean_settled_pnl_with_fee"] == pytest.approx(
            row["mean_settled_pnl"] - 0.005 * row["mean_fills"]
        )
        subtotal = sum(
            asset["markets"] * asset["policies"][name]["mean_settled_pnl"]
            for asset in rows["by_asset"].values()
        )
        assert subtotal / rows["all"]["markets"] == pytest.approx(row["mean_settled_pnl"])
