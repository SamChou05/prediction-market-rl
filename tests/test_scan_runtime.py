"""Scanner scheduling and paper accounting with temporary SQLite and no public reads."""

import csv
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest

from pmrl import scan_ledger, scanner

START = 1_800_000_000
FIRST_MS = (START + scanner.FIRST) * 1000
LAST_MS = (START + scanner.LAST) * 1000


def _observation(symbol, start, now, reason=""):
    index = scanner.SYMBOLS.index(symbol) % 2
    signal = {
        "index": index,
        "side": ["Up", "Down"][index],
        "probability": 0.6,
        "midpoint": 0.375,
        "ask": 0.38,
        "edge": 0.205,
    }
    row = {
        "symbol": symbol,
        "start": start,
        "began_ms": now,
        "finished_ms": now + 1000,
        "version": scanner.VERSION,
        "shares": scanner.SHARES,
        "status": "skip" if reason else "trade",
        "reason": reason,
    }
    if reason == "Public feed unavailable":
        return row
    return {
        **row,
        "market": {"id": f"{symbol}-{start}", "symbol": symbol, "start": start, "url": ""},
        "reference": {"spot": 100, "anchor": 99, "sigma": 0.01},
        "signal": signal,
        "recheck": {
            **signal,
            "cost": 4.0,
            "fee": 0.05,
            "buffer": 0.05,
            "vwap": 0.39,
            "edge": 0.0 if reason else 0.2,
        },
    }


@pytest.fixture
def lab(tmp_path, monkeypatch):
    state = SimpleNamespace(
        now=FIRST_MS,
        calls=[],
        checks=[],
        outcomes={},
        skips={},
        path=scanner.scanner_path(tmp_path / "desk.sqlite3"),
    )

    def observe(client, symbol, start):
        state.calls.append((symbol, start))
        return _observation(symbol, start, state.now, state.skips.get(symbol, ""))

    def resolve(client, market, index):
        state.checks.append((market["symbol"], market["start"], index))
        result = state.outcomes.get(market["symbol"])
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(scanner, "observe", observe)
    monkeypatch.setattr(scanner, "check_outcome", resolve)
    monkeypatch.setattr(scanner, "now_ms", lambda: state.now)
    monkeypatch.setattr(scan_ledger, "now_ms", lambda: state.now)
    state.app = scanner.Scanner(object(), state.path)
    yield state
    state.app.close()


@pytest.mark.parametrize(
    ("now", "eligible"),
    [(FIRST_MS - 1, False), (FIRST_MS, True), (LAST_MS - 1, True), (LAST_MS, False)],
)
def test_decision_window_inclusive_start_exclusive_end(lab, now, eligible):
    lab.now = now
    lab.skips = dict.fromkeys(scanner.SYMBOLS, "Public feed unavailable")
    lab.app.toggle(True)
    lab.app.tick()
    assert len(lab.calls) == (len(scanner.SYMBOLS) if eligible else 0)
    assert lab.app.next_scan() == START + scanner.FIRST + (0 if now < FIRST_MS else 300)
    assert not lab.checks


def test_skips_are_audited_and_never_retried_after_restart(lab):
    lab.skips = {"SOL": "Edge vanished on recheck", "XRP": "Public feed unavailable"}
    lab.app.toggle(True)
    assert lab.app.status()["observations"] == 0
    lab.app.tick()
    report = lab.app.status()
    assert report["observations"] == 4 and report["trades"] == 2
    assert report["cash"] == scanner.BANKROLL - 8
    assert report["next_ms"] == FIRST_MS + 300_000
    rows = {r["symbol"]: r for r in report["recent"]}
    assert rows["SOL"]["confirmed_edge"] == 0.0 and rows["SOL"]["cost"] is None
    assert rows["XRP"]["market_id"] is None and rows["XRP"]["side"] is None
    assert rows["BTC"]["cost"] == 4.0 and rows["ETH"]["side"] == "Down"
    for symbol, reason in lab.skips.items():
        assert rows[symbol]["reason"] == reason and rows[symbol]["result"] is None
    exported = lab.app.ledger.export().decode("utf-8-sig")
    assert list(csv.DictReader(io.StringIO(exported))) == [
        {k: "" if v is None else str(v) for k, v in row.items()} for row in report["recent"]
    ]

    lab.app.tick()
    lab.app.close()
    lab.app = scanner.Scanner(object(), lab.path)
    assert lab.app.status()["enabled"]
    lab.skips.clear()
    lab.app.tick()
    assert sorted(lab.calls) == sorted((s, START) for s in scanner.SYMBOLS)
    assert lab.app.ledger.rows() == report["recent"]
    # A later decision window considers only the current market, with no backfill.
    lab.now += 3 * 300_000
    lab.app.tick()
    assert lab.app.ledger.seen(START + 900) == set(scanner.SYMBOLS)
    assert not lab.app.ledger.seen(START + 300)


def test_partial_window_resumes_only_missing_symbols_and_keeps_first_attempt(lab):
    first = _observation("BTC", START, FIRST_MS, "Public feed unavailable")
    assert lab.app.ledger.record(first)
    assert not lab.app.ledger.record(_observation("BTC", START, FIRST_MS))
    lab.app.tick(once=True)
    assert {s for s, _ in lab.calls} == set(scanner.SYMBOLS) - {"BTC"}
    assert not lab.app.ledger.enabled()
    assert lab.app.ledger.rows()[0]["status"] == "skip"


def test_paused_scanner_and_explicit_one_shot(lab):
    with pytest.raises(ValueError):
        lab.app.toggle(1)
    lab.app.tick()
    assert not lab.calls and not lab.app.ledger.rows()
    lab.app.tick(once=True)
    assert len(lab.calls) == 4
    assert not lab.app.status()["enabled"]
    lab.app.toggle(True)
    lab.app.toggle(False)
    lab.now += 300_000
    lab.app.tick()
    assert len(lab.calls) == 4 and not lab.checks


def test_no_overlapping_scan_or_late_writes_when_paused_in_flight(lab, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    observe = scanner.observe

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return observe(*args)

    monkeypatch.setattr(scanner, "observe", blocked)
    lab.app.toggle(True)
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(lab.app.tick)
        try:
            assert entered.wait(5)
            assert lab.app.status()["busy"]
            lab.app.tick()  # A second trigger while the first scan holds the lock.
            lab.app.toggle(False)
        finally:
            release.set()
        future.result(timeout=5)
    assert len(lab.calls) == 4
    assert not lab.app.status()["busy"] and not lab.app.ledger.rows()


@pytest.mark.parametrize("problem", [None, httpx.ReadTimeout("timeout"), ValueError("ambiguous")])
def test_settlement_grace_period_throttle_and_write_once(lab, problem):
    lab.skips = {s: "Public feed unavailable" for s in scanner.SYMBOLS if s != "ETH"}
    lab.app.toggle(True)
    lab.app.tick()
    lab.outcomes["ETH"] = problem
    lab.now = START * 1000 + 329_999
    lab.app.tick()
    assert not lab.checks
    lab.now += 1
    lab.app.tick()
    assert lab.checks == [("ETH", START, 1)]
    report = lab.app.status()
    assert report["pending_errors"] == int(problem is not None)
    assert report["positions"][0]["result"] is None
    assert report["cash"] == scanner.BANKROLL - 4

    lab.outcomes["ETH"] = 1
    lab.now += 59_999
    lab.app.tick()
    assert len(lab.checks) == 1
    lab.now += 1
    lab.app.tick()
    assert len(lab.checks) == 2
    settled = lab.app.status()
    assert settled["cash"] == scanner.BANKROLL + scanner.SHARES - 4
    assert settled["pending_errors"] == 0
    assert settled["positions"][0]["result"] == 1
    assert settled["positions"][0]["pnl"] == scanner.SHARES - 4
    lab.app.ledger.settle("ETH", START, 0)
    assert lab.app.ledger.rows() == settled["recent"]
    assert not lab.app.ledger.pending()


@pytest.mark.parametrize("cap", ["BANKROLL", "MAX_OPEN"])
def test_cap_blocks_whole_positions_and_losses_only_release_exposure(lab, monkeypatch, cap):
    for module in (scanner, scan_ledger):
        monkeypatch.setattr(module, cap, 8.0)
    lab.app.toggle(True)
    lab.app.tick()
    report = lab.app.status()
    assert report["trades"] == 2 and report["cash"] == scanner.BANKROLL - 8
    assert report["stats"]["open_cost"] == 8
    limited = [r for r in report["recent"] if r["status"] == "skip"]
    assert len(limited) == 2
    assert all(r["reason"] == "Paper capital limit" and r["cost"] is None for r in limited)
    lab.outcomes = dict.fromkeys(scanner.SYMBOLS, 0)
    lab.now = START * 1000 + 330_000
    lab.app.tick()
    assert len(lab.checks) == 2
    assert lab.app.status()["stats"]["open_cost"] == 0
    assert lab.app.status()["cash"] == scanner.BANKROLL - 8
    lab.now = FIRST_MS + 300_000
    lab.app.tick()
    # Lost principal cannot be spent again. A pure open-exposure cap has room now.
    assert lab.app.status()["trades"] == (2 if cap == "BANKROLL" else 4)


def test_invalid_settlement_cannot_turn_a_pending_trade_into_a_payout(lab):
    lab.app.tick(once=True)
    with pytest.raises(ValueError):
        lab.app.ledger.settle("BTC", START, True)
    assert all(r["result"] is None for r in lab.app.ledger.rows())


def test_pending_checks_are_bounded_and_move_on_to_unchecked_positions(lab):
    for start in range(START, START + 1200, 300):
        for symbol in scanner.SYMBOLS:
            lab.app.ledger.record(_observation(symbol, start, (start + scanner.FIRST) * 1000))
    lab.now = (START + 900 + 330) * 1000
    lab.app.tick(once=True)
    assert len(lab.checks) == 12
    lab.app.tick(once=True)
    assert len(lab.checks) == len(set(lab.checks)) == 16
    lab.app.tick(once=True)
    assert len(lab.checks) == 16


def test_weekly_review_keeps_first_skips_and_excludes_cutoff_window(lab):
    lab.skips = dict.fromkeys(scanner.SYMBOLS, "Public feed unavailable")
    lab.app.tick(once=True)
    lab.skips.clear()
    cutoff = START + 168 * 3600
    lab.now = (cutoff - 300 + scanner.FIRST) * 1000
    lab.app.tick(once=True)
    lab.now += 300_000
    lab.app.tick(once=True)
    report = lab.app.status()
    assert report["observations"] == 12 and report["trades"] == 8
    review = report["review"]
    assert review["cutoff"] == cutoff and review["observations"] == 8
    assert review["stats"]["open_cost"] == 16
    assert report["stats"]["open_cost"] == 32


def test_incompatible_scanner_version_cannot_reuse_the_same_ledger(lab, monkeypatch):
    monkeypatch.setattr(scan_ledger, "VERSION", "different-test-version")
    with pytest.raises(ValueError, match="version"):
        scan_ledger.Ledger(lab.path)


def test_outcome_fetch_paused_before_commit_does_not_write(lab, monkeypatch):
    lab.app.toggle(True)
    lab.app.tick()
    lab.now = START * 1000 + 330_000

    def pause_after_request(*args):
        lab.app.toggle(False)
        return 1

    monkeypatch.setattr(scanner, "check_outcome", pause_after_request)
    lab.app.tick()
    assert all(t["checked_ms"] is None and t["result"] is None for t in lab.app.ledger.rows())
