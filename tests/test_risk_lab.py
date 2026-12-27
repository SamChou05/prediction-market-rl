"""Check that the offline teaching page uses the published paired results."""

import json
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("experiments.risk_lab")


def test_frozen_policy_calculator_matches_all_study_means(lab):
    page = lab.PAGE.read_text()
    assert page == lab.render(page)
    assert "https://" not in page
    embedded = json.loads(page.split(lab.BEGIN)[1].split(lab.END)[0])
    assert embedded == lab.means()
    for phase in ("default", "matched", "fee", "selection", "news", "combined"):
        source = "default" if phase == "matched" else phase
        study = json.loads((lab.ROOT / f"metrics/replication-{source}.json").read_text())
        fee = study["config"]["fee"]
        metrics = study["matched_subset"] if phase == "matched" else study
        entry = embedded["matched" if phase == "fee" else phase]
        assert entry["scenarios"] == metrics["scenarios"]
        if phase != "fee":
            assert entry["fee"] == fee
        for name, policy in entry["policies"].items():
            expected = metrics["policies"][name]
            pnl = policy["gross"] - policy["shares"] * fee
            assert pnl == pytest.approx(expected["mean_pnl"])
            assert pnl - policy["penalty"] == pytest.approx(expected["mean_reward"])


def test_missing_data_block_cannot_be_refreshed(lab):
    with pytest.raises(ValueError):
        lab.render("<html></html>")
