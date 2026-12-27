"""Synthetic-only checks of prospective scoring, with no live traffic or trained models."""

import csv
import json
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from pmrl.agents import baseline
from pmrl.flow import Frame, Trade
from pmrl.spec import BookSnapshot


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = import_module("experiments.stream_score")
    policies = {name: baseline("fixed") for name in ("fixed", "inventory", "q", "dqn", "ppo")}
    monkeypatch.setattr(module, "_policies", lambda: (policies, {}))
    return module


@pytest.fixture
def root():
    with TemporaryDirectory() as folder:
        yield Path(folder)


def _tape(root, hour, *, n=240, payout=None, gap=False, source_delay=300, day=27, rise=False):
    start = int(datetime(2026, 12, day, hour, tzinfo=UTC).timestamp())
    token = str(1000 + hour)
    slug = f"btc-updown-5m-{start}"
    first = (start + 300 - n) * 1000
    with (root / f"{hour:02}.jsonl").open("w") as stream:
        for i in range(n):
            now = first + i * 1000
            broken = gap and i == 1
            bid, ask = (0.48, 0.50) if i == 0 else (0.43, 0.45)
            if rise and i == n - 1:
                bid, ask = 0.44, 0.46
            book = BookSnapshot(now, token, bid, ask, 10, 10, gap_before=broken)
            # First a print through the bid, then two touches with different volume.
            volume = {1: 5, 2: 5, 3: 15}.get(i)
            trade = (
                Trade(
                    now - 600, now - 1000 + source_delay, 0.47 if i == 1 else 0.43, volume, "SELL"
                )
                if volume
                else None
            )
            frame = Frame(
                now, book, (trade,) if trade else (), broken, now - 600, now - 1000 + source_delay
            )
            stream.write(json.dumps(asdict(frame)) + "\n")
    meta = {
        "status": "complete",
        "requested_seconds": 300,
        "frames": n,
        "books": n,
        "trades": 3,
        "bytes": 10000,
        "first_frame_ms": first,
        "last_frame_ms": (start + 299) * 1000,
        "gaps": int(gap),
        "market": {
            "slug": slug,
            "token_id": token,
            "start_ms": start * 1000,
            "end_ms": (start + 300) * 1000,
            "min_size": 5,
            "tick_size": 0.01,
            "condition_id": f"0x{hour:064x}",
        },
    }
    (root / f"{hour:02}.metadata.json").write_text(json.dumps(meta))
    if payout is not None:
        outcome = {"token_id": token, "start": start, "settlement": payout}
        (root / f"{hour:02}.outcome.json").write_text(json.dumps(outcome))
    return meta


def test_complete_grid_has_one_row_per_admitted_hour_and_matching_metadata(scorer, root):
    _tape(root, 10, payout=1)
    _tape(root, 11, payout=0)
    _tape(root, 12, rise=True)
    _tape(root, 13, n=239)
    (root / "14.metadata.json").write_text('{"status":"failed","error":"TimeoutError"}')
    (root / "15.metadata.json").write_text('{"status":"recording"}')
    _tape(root, 16)
    (root / "16.jsonl").unlink()
    out = root / "scores"
    scorer.main(["--root", str(root), "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["date_utc"] == "2026-12-27" and summary["full_registered_schedule"]
    assert summary["admitted"] == 3 and summary["resolved"] == 2
    assert [a["status"] for a in summary["attempts"]] == [
        "admitted",
        "admitted",
        "admitted",
        "sparse",
        "failed",
        "incomplete",
        "missing_frames",
        "missing_metadata",
    ]
    with (out / "sessions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60 * 3 + 5
    assert len(summary["groups"]) == 60
    assert len({(g["rule"], g["latency_ms"], g["policy"]) for g in summary["groups"]}) == 60
    for group in summary["groups"]:
        assert group["events"] == 3 and group["resolved_events"] == 2
        sample = [
            r for r in rows if all(r[k] == str(group[k]) for k in ("rule", "latency_ms", "policy"))
        ]
        assert [r["hour"] for r in sample] == ["10", "11", "12"]
        assert [r["token_id"] for r in sample] == ["1010", "1011", "1012"]
        assert [r["settlement"] for r in sample] == ["1", "0", ""]
        assert sample[2]["settled_pnl"] == ""
        assert [float(r["last_mid"]) for r in sample] == pytest.approx([0.44, 0.44, 0.45])
        assert [float(r["mid_change"]) for r in sample] == pytest.approx([-0.05, -0.05, -0.04])
        expected = {"snapshot": 1, "through": 1, "queue": 2, "front": 3}[group["rule"]]
        if group["latency_ms"] == 500:
            expected = 0
        assert group["mean_fills"] == expected
        assert group["mean_abs_inventory"] == expected * 5
        if expected == 1:
            assert group["mean_marked_pnl"] == pytest.approx((-0.20 - 0.20 - 0.15) / 3)
            assert group["mean_settled_pnl"] == pytest.approx((2.60 - 2.40) / 2)
    for r in rows:
        if r["status"] != "admitted":
            assert r["fills"] == r["marked_pnl"] == r["settled_pnl"] == ""
    with pytest.raises(FileExistsError):
        scorer.run(root, out)


@pytest.mark.parametrize("gap,source_delay", [(True, 300), (False, 250), (False, 1010)])
def test_gap_and_activation_guards_agree_for_books_and_prints(scorer, root, gap, source_delay):
    _tape(root, 11, gap=gap, source_delay=source_delay)
    info, frames = scorer._attempt(root, 11)
    assert info["status"] == "admitted"
    for rule in ("snapshot", "through"):
        row = scorer._result(info, frames, rule, 250, "fixed", baseline("fixed"))
        assert row["fills"] == 0
        assert row["settled_pnl"] is None


def test_subset_with_bad_outcome_keeps_marked_only(scorer, root):
    _tape(root, 17, payout=True)  # A boolean must not be accepted as an integer payout.
    out = root / "partial"
    scorer.main(["--root", str(root), "--out", str(out), "--hours", "17"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["selected_hours_utc"] == [17]
    assert summary["attempts"][0]["resolution"] == "invalid"
    assert all(g["mean_settled_pnl"] is None for g in summary["groups"])
    assert any(g["mean_marked_pnl"] for g in summary["groups"])


def test_fail_closed_on_identity_clock_and_coverage_errors(scorer, root):
    meta = _tape(root, 15, payout=1)
    (root / "15.outcome.json").write_text('{"start": 0,"token_id":"1015","settlement":1}')
    info, _ = scorer._attempt(root, 15)
    assert info["resolution"] == "invalid" and info["settlement"] is None
    start = meta["market"]["start_ms"] // 1000
    bad_outcome = {"start": start, "token_id": "999", "settlement": 1}
    (root / "15.outcome.json").write_text(json.dumps(bad_outcome))
    assert scorer._attempt(root, 15)[0]["settlement"] is None
    for bad in [
        {"frames": 241},
        {"requested_seconds": 30},
        {"market": {**meta["market"], "token_id": "999"}},
        {"market": {**meta["market"], "start_ms": 0}},
    ]:
        (root / "15.metadata.json").write_text(json.dumps({**meta, **bad}))
        info, frames = scorer._attempt(root, 15)
        assert info["status"] == "invalid" and not frames
    with pytest.raises(ValueError, match="distinct"):
        scorer.run(root, root / "scores", [10, 10])
    with pytest.raises(ValueError, match="Duplicate"):
        scorer._study(
            [
                ({"status": "admitted", "hour": h, "start": h, "token_id": "42"}, [])
                for h in (10, 11)
            ],
            {},
        )


def test_missing_attempts_never_become_zero_profit(scorer, root):
    summary, rows = scorer._study([scorer._attempt(root, 10)], {"fixed": baseline("fixed")})
    assert len(rows) == 1 and summary["resolved"] == summary["admitted"] == 0
    assert all(g["mean_marked_pnl"] is g["mean_settled_pnl"] is None for g in summary["groups"])


def test_other_date_bounds_and_two_digit_hours(scorer, root):
    _tape(root, 0, day=28, payout=0)
    _tape(root, 23, day=28, payout=1)
    _tape(root, 11, day=27, payout=1)
    out = root / "subsample"
    scorer.main(
        ["--root", str(root), "--out", str(out), "--date", "2026-12-28", "--hours", "0", "11", "23"]
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["date_utc"] == "2026-12-28" and not summary["full_registered_schedule"]
    assert summary["resolved"] == summary["admitted"] == 2
    assert [a["status"] for a in summary["attempts"]] == ["admitted", "invalid", "admitted"]
    assert "00.jsonl" in summary["sha256"]["inputs"]
    for hour in [-1, 24]:
        with pytest.raises(ValueError, match="UTC hours"):
            scorer.run(root, root / "bad", [hour], "2026-12-28")
    with pytest.raises(ValueError, match="date"):
        scorer.run(root, root / "bad", [10], "20261228")


def test_supplement_reuses_coverage_and_keeps_primary_intact(scorer, root):
    supplement = import_module("experiments.clock_check")
    _tape(root, 10, payout=1, source_delay=1010)
    _tape(root, 11, n=239)
    primary = root / "main"
    scorer.run(root, primary)
    before = (primary / "summary.json").read_bytes()
    alternative = root / "sensitivity.json"
    adjusted = supplement.run(root, primary, alternative)
    assert adjusted == json.loads(alternative.read_text())
    assert adjusted["admitted"] == adjusted["resolved"] == 1
    assert not any(g["mean_fills"] for g in json.loads(before)["groups"])
    for obs in adjusted["coverage"]:
        assert obs["hour"] == 10
        original = {
            "usable_intervals": 239,
            "timely_book_intervals": 0,
            "contiguous_prints": 3,
            "timely_prints": 0,
        }
        assert obs["original"] == original
        assert obs["capped"] == (
            original
            if obs["latency_ms"] == 500
            else dict(original, timely_book_intervals=239, timely_prints=3)
        )
    for group in adjusted["groups"]:
        if group["rule"] in ("snapshot", "through"):
            assert group["mean_fills"] == (0 if group["latency_ms"] == 500 else 1)
    assert (primary / "summary.json").read_bytes() == before
    with pytest.raises(FileExistsError):
        supplement.run(root, primary, alternative)
    modified = json.loads(before)
    modified["groups"][0]["mean_fills"] = 55
    (primary / "summary.json").write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="unmodified replay"):
        supplement.run(root, primary, root / "drifted.json")
    (primary / "summary.json").write_bytes(before)
    (root / "10.outcome.json").write_text("{}")
    with pytest.raises(ValueError, match="changed recording"):
        supplement.run(root, primary, root / "changed.json")
