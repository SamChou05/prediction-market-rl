"""Time-controlled two-pass paper execution on artificial, public-style books."""

from types import SimpleNamespace

import httpx
import pytest

from pmrl import scan_engine as engine


@pytest.fixture
def tape(monkeypatch):
    state = SimpleNamespace(
        start=1_800_000_000,
        now=1_800_000_120_000,
        ticks=[],
        up=0.65,
        rate=0.05,
        lag=0,
        ref_lag=0,
        offset=0,
        change=0,
        delay=1000,
        size=50,
    )

    def market(client, symbol, start):
        return dict(tokens=["45", "46"], min_size=5, outcomes=["Up", "Down"], fee_rate=state.rate)

    def ref(client, symbol, start):
        return dict(up=state.up, received_ms=state.now, source_ms=state.now - state.ref_lag)

    def fetch(client, market, index):
        state.ticks.append((index, state.now))
        confirm = len(state.ticks) == 3
        ask = (0.50 if index == 0 else 0.52) + (state.change if confirm else 0)
        return dict(
            token_id=market["tokens"][index],
            tick=0.01,
            min_size=5,
            bids=[[round(ask - 0.02, 2), 10]],
            asks=[[round(ask, 2), 4], [round(ask + 0.01, 2), state.size]],
            source_ms=state.now - state.lag + (state.offset if confirm else 0),
            received_ms=state.now,
        )

    def sleep(seconds):
        assert seconds >= 1
        state.now += state.delay

    monkeypatch.setattr(engine, "current_market", market)
    monkeypatch.setattr(engine, "reference", ref)
    monkeypatch.setattr(engine, "fetch_book", fetch)
    monkeypatch.setattr(engine, "now_ms", lambda: state.now)
    monkeypatch.setattr(engine.time, "sleep", sleep)
    return state


def test_fill_at_new_ask_with_depth_fee_and_penalty(tape):
    tape.change = 0.02
    data = engine.observe(None, "BTC", tape.start)
    assert data["status"] == "trade"
    assert [idx for idx, t in tape.ticks] == [0, 1, 0]
    assert tape.ticks[2][1] - tape.ticks[1][1] == 1000
    assert data["signal"]["midpoint"] == 0.49
    assert data["signal"]["ask"] == 0.50
    new = data["recheck"]
    fee = 0.05 * (4 * 0.52 * 0.48 + 6 * 0.53 * 0.47)
    assert new["cost"] == pytest.approx(5.26 + fee + 0.05)
    assert new["levels"] == 2
    assert new["edge"] == pytest.approx(0.65 - new["cost"] / 10)
    assert new["fee"] == pytest.approx(fee)
    assert data["confirmation"]["asks"] == [[0.52, 4], [0.53, 50]]


def test_can_pick_down(tape):
    tape.up = 0.3
    data = engine.observe(None, "ETH", tape.start)
    assert data["status"] == "trade"
    assert data["signal"]["probability"] == 0.7
    assert data["recheck"]["side"] == "Down"
    assert tape.ticks[-1][0] == 1


@pytest.mark.parametrize(
    "key,value,reads",
    [
        ("up", 0.54, 2),
        ("lag", 5100, 2),
        ("rate", None, 2),
        ("ref_lag", 9700, 3),
        ("size", 5, 2),
        ("offset", -1000, 3),
        ("delay", 800, 3),
        ("change", 0.13, 3),
        ("up", 0.50, 2),
        ("now", 1_800_000_209_500, 3),
        ("now", 1_800_000_119_999, 0),
        ("now", 1_800_000_210_000, 0),
    ],
)
def test_guardrails_skip_without_rerouting(tape, key, value, reads):
    setattr(tape, key, value)
    data = engine.observe(None, "BTC", tape.start)
    assert data["status"] == "skip" and data["reason"]
    assert len(tape.ticks) == reads


def test_network_failure_skips_one_symbol(tape, monkeypatch):
    def failure(*args):
        raise httpx.ReadTimeout("timeout")

    monkeypatch.setattr(engine, "reference", failure)
    data = engine.observe(None, "XRP", tape.start)
    assert data["status"] == "skip" and data["reason"] == "Public feed unavailable"
    assert not tape.ticks


@pytest.mark.parametrize(("up", "result"), [(0.65, None), (0.3, 0), (0.65, 1)])
def test_independent_decimal_audit_checks_both_walks(tape, up, result, tmp_path):
    import math
    import runpy
    import sqlite3
    from pathlib import Path
    from statistics import NormalDist

    from pmrl.scan_ledger import Ledger

    check = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "experiments/audit_scanner.py")
    )["audit"]
    ledger = Ledger(tmp_path / "study.sqlite3")
    tape.up = up
    row = engine.observe(None, "BTC", tape.start)
    assert row["status"] == "trade"
    sigma = 0.001
    sd = math.hypot(sigma * math.sqrt(140 / 60), 0.0002)
    row["reference"].update(
        raw_sigma=sigma, anchor=1.0, spot=math.exp(NormalDist().inv_cdf(up) * sd)
    )
    ledger.record(row)
    if result is not None:
        ledger.settle("BTC", tape.start, result)
    verified = check(ledger.path)
    assert verified["verified_entries"] == 1
    assert verified["net_pnl"] == pytest.approx(ledger.report()["stats"]["pnl"])
    assert verified["open_cost"] == pytest.approx(ledger.report()["stats"]["open_cost"])
    db = sqlite3.connect(ledger.path)
    with db:
        db.execute("UPDATE observations SET cost=cost+0.01")
    db.close()
    with pytest.raises(ValueError, match="ledger cost"):
        check(ledger.path)
