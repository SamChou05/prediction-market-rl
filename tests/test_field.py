import json
from dataclasses import asdict, replace
from pathlib import Path
from runpy import run_path

import pytest

from pmrl.agents import train
from pmrl.spec import BookSnapshot, MarketConfig

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = run_path(str(ROOT / "experiments/field.py"))
analyze = SCRIPT["analyze"]
EXAMPLE = ROOT / "data/examples/synthetic.jsonl"
A = BookSnapshot(1000, "x", 0.48, 0.50, 4, 8)
B = BookSnapshot(2000, "x", 0.46, 0.48, 4, 8)
C = BookSnapshot(3000, "x", 0.48, 0.50, 4, 8)


def tape(tmp_path, *books):
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(asdict(b)) + "\n" for b in books))
    return path


def test_cli_frozen_example_and_exposure(capsys):
    argv = [str(EXAMPLE), "--steps", "12", "--latency-ms", "0", "4900", "--max-age-ms", "5000"]
    SCRIPT["main"](argv)
    report = json.loads(capsys.readouterr().out)
    assert report == analyze(EXAMPLE, steps=12, latency_ms=[0, 4900], max_age_ms=[5000])
    assert report["settings"]["max_gap_ms"] == 8000
    default, delayed = report["scenarios"]
    result = default["policies"]["fixed"]
    assert result["fills"] == 5
    assert result["inventory"] == 1
    assert result["pnl_if_zero"] == pytest.approx(-0.44)
    assert result["pnl_if_one"] == pytest.approx(0.56)
    assert result["marked_pnl"] == pytest.approx(-0.05)
    assert result["markouts"]["through"] == pytest.approx(
        {"n": 5, "mean_now": -0.022, "n_next": 4, "mean_next": -0.0175}
    )
    assert delayed["policies"]["fixed"]["fills"] == 0
    assert delayed["policies"]["fixed"]["markouts"]["touch"]["n"] == 0


def test_quality_and_ages_across_settings(tmp_path):
    path = tape(
        tmp_path,
        replace(A, source_ms=900),
        replace(A, timestamp_ms=2000, source_ms=900, bid_size=3),
        replace(B, timestamp_ms=3000, source_ms=800),
        replace(B, timestamp_ms=14000),
    )
    report = analyze(path, latency_ms=[0, 0], max_age_ms=[5000, 100])
    data = report["tape"]
    assert data["price_changes"] == data["depth_only_changes"] == data["gaps"] == 1
    assert data["unknown_source"] == data["source_regressions"] == 1
    assert data["distinct_source_ms"] == 2
    assert data["interval_ms"] == pytest.approx({"p50": 1000, "p95": 10000, "max": 11000})
    assert data["source_age_ms"] == pytest.approx({"p50": 1100, "p95": 2090, "max": 2200})
    loose, tight = report["scenarios"]
    assert loose["stale"] == 1
    assert tight["stale"] == 2


def test_touch_is_diagnostic_for_both_sides_and_respects_latency(tmp_path):
    path = tape(tmp_path, A, replace(B, source_ms=1500), C)
    default, delayed = analyze(path, latency_ms=[0, 500], max_age_ms=[5000])["scenarios"]
    fixed = default["policies"]["fixed"]
    assert fixed["touches"] == 2
    assert fixed["markouts"]["touch"] == pytest.approx(
        {"n": 2, "mean_now": -0.01, "n_next": 1, "mean_next": 0.01}
    )
    assert fixed["fills"] == fixed["inventory"] == fixed["marked_pnl"] == 0
    assert delayed["policies"]["fixed"]["markouts"]["touch"]["n"] == 1


def test_unknown_source_and_thin_book(tmp_path):
    report = analyze(tape(tmp_path, A, replace(B, ask_size=0.99)))
    assert report["tape"]["source_age_ms"] is None
    assert report["tape"]["unknown_source"] == 2
    fixed = report["scenarios"][0]["policies"]["fixed"]
    assert fixed["touches"] == 1
    assert fixed["markouts"]["touch"]["n"] == 0
    assert fixed["markouts"]["touch"]["mean_now"] is None


def test_explicit_gap_within_threshold_and_short_horizon(tmp_path):
    path = tape(tmp_path, A, replace(B, gap_before=True), C)
    report = analyze(path, latency_ms=[0], max_age_ms=[500], steps=1)
    assert report["tape"]["gaps"] == 1
    case = report["scenarios"][0]
    assert case["decisions_past_horizon"] == 2
    assert case["policies"]["fixed"]["touches"] == 1


@pytest.mark.parametrize(
    "last",
    [replace(C, timestamp_ms=12_000), replace(C, source_ms=100), replace(C, tick_size=0.001)],
)
def test_no_forward_markout_through_gaps_staleness_or_price_grid_change(tmp_path, last):
    path = tape(tmp_path, A, replace(B, ask=0.47), last)
    case = analyze(path, latency_ms=[0], max_age_ms=[500])["scenarios"][0]
    through = case["policies"]["fixed"]["markouts"]["through"]
    assert through["n"] == 1
    assert through["n_next"] == 0
    assert through["mean_next"] is None


def test_missing_marks_and_no_intervals(tmp_path):
    report = analyze(tape(tmp_path, replace(A, source_ms=0)), max_age_ms=[100])
    assert report["tape"]["interval_ms"] is None
    case = report["scenarios"][0]
    assert case["status"] == "all_stale"
    assert case["policies"]["fixed"]["marked_pnl"] is None


def test_checkpoint_configuration_applies_to_all_policies(tmp_path):
    config = MarketConfig(steps=4, fee=0.01, order_size=2, max_inventory=3)
    model = tmp_path / "q.json"
    train("q", config, 64, 17).save(model)
    path = tape(tmp_path, A, replace(B, ask=0.47))
    report = analyze(path, model=model, steps=2)
    assert report["settings"]["steps"] == 2
    assert report["model"]["training_horizon"] == 4
    assert report["model"]["seed"] == 17
    policies = report["scenarios"][0]["policies"]
    assert set(policies) == {"fixed", "inventory", "q"}
    assert policies["fixed"]["inventory"] == 2
    assert policies["fixed"]["fees"] == pytest.approx(0.02)


def test_cli_rejects_empty_corrupt_and_nonchronological_tapes(tmp_path, capsys):
    for books in ([], [A, A], [A, replace(B, token_id="z")]):
        path = tape(tmp_path, *books)
        with pytest.raises(SystemExit, match="2"):
            SCRIPT["main"]([str(path)])
        streams = capsys.readouterr()
        assert streams.out == ""
        assert ("test.jsonl:2:" if books else "empty tape") in streams.err
    path.write_text("bad JSON")
    with pytest.raises(ValueError, match="test.jsonl:1:"):
        analyze(path)
