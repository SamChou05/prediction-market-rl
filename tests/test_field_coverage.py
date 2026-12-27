import json
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path

import pytest

from pmrl.spec import BookSnapshot


@pytest.fixture
def coverage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("experiments.field_coverage")


def tape(tmp_path, *books):
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(asdict(book)) + "\n" for book in books))
    return path


def book(ms, bid=0.48, ask=0.49):
    return BookSnapshot(ms, "x", bid, ask, 4, 8, source_ms=ms)


def test_cli_gaps_strict_crosses_and_touch(tmp_path, coverage, capsys):
    path = tape(
        tmp_path,
        book(0),
        book(8000, 0.49, 0.50),  # exactly eight seconds, touch only
        book(16_001, 0.51, 0.52),
        replace(book(21_001), gap_before=True),
        book(26_001, 0.45, 0.46),
        replace(book(31_001, 0.45, 0.46), bid_size=3),
    )
    coverage.main([str(path)])
    result = json.loads(capsys.readouterr().out)
    assert result["gaps"] == {"pairs": 2, "price_changes": 2, "strict_crosses": 2}
    assert result["contiguous"] == {"pairs": 3, "price_changes": 2, "strict_crosses": 1}
    assert result["tape"]["price_changes"] == 4
    for age in result["age_limits"]:
        assert age["fresh_contiguous"] == result["contiguous"]
        assert all(row["pairs"] == 3 for row in age["by_latency"])


def test_strict_activation_and_inclusive_age_boundaries(tmp_path, coverage):
    path = tape(
        tmp_path,
        book(1000),
        replace(book(6000), source_ms=1000),
        replace(book(11_000, 0.49, 0.50), source_ms=6250),
        replace(book(16_000, 0.46, 0.47), source_ms=12_000),
        replace(book(21_000, 0.46, 0.47), source_ms=17_001),
    )
    for age in coverage.analyze(path)["age_limits"]:
        assert age["fresh_rows"] == 5
        assert age["fresh_contiguous"]["pairs"] == 4
        assert age["by_latency"] == [
            {"latency_ms": 0, "pairs": 3, "price_changes": 2, "strict_crosses": 1},
            {"latency_ms": 250, "pairs": 2, "price_changes": 1, "strict_crosses": 1},
            {"latency_ms": 1000, "pairs": 1, "price_changes": 0, "strict_crosses": 0},
        ]


def test_fresh_endpoints_regression_tick_and_missing_timestamp(tmp_path, coverage):
    path = tape(
        tmp_path,
        book(10_000),
        replace(book(15_000), source_ms=9999),
        replace(book(20_000), source_ms=14_999),
        book(25_000),
        replace(book(30_000), source_ms=None),
        replace(book(35_000), tick_size=0.001),
    )
    result = coverage.analyze(path)
    assert result["tape"]["source_regressions"] == result["tape"]["unknown_source"] == 1
    tight, loose = result["age_limits"]
    assert (tight["max_age_ms"], loose["max_age_ms"]) == (5000, 60_000)
    assert (tight["fresh_rows"], loose["fresh_rows"]) == (4, 5)
    for age, count in [(tight, 1), (loose, 2)]:
        assert age["fresh_contiguous"]["pairs"] == count
        assert all(row["pairs"] == count for row in age["by_latency"])


def test_short_and_invalid_tapes(tmp_path, coverage):
    assert coverage.analyze(tape(tmp_path, book(1)))["contiguous"]["pairs"] == 0
    with pytest.raises(ValueError, match="empty tape"):
        coverage.analyze(tape(tmp_path))
    with pytest.raises(ValueError, match="strictly increasing"):
        coverage.analyze(tape(tmp_path, book(2), book(1)))
