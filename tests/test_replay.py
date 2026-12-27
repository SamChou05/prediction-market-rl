import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from pmrl.agents.baselines import baseline
from pmrl.replay import ReplayEngine, read_books, replay, validate_snapshot
from pmrl.spec import Action, BookSnapshot, MarketConfig

TAPE = Path(__file__).resolve().parents[1] / "data/examples/synthetic.jsonl"
FIRST = BookSnapshot(1000, "yes", 0.48, 0.50, 5, 15)
LOW = BookSnapshot(2000, "yes", 0.44, 0.46, 20, 20)
HIGH = BookSnapshot(3000, "yes", 0.52, 0.54, 1, 3)
CONFIG = MarketConfig(steps=2, max_inventory=2, risk_penalty=0.01, fee=0.002)


class Recorder:
    def __init__(self):
        self.states = []

    def act(self, observation):
        self.states.append(observation)
        return Action.JOIN


def test_one_pass_replay_accounts_for_fills_before_next_decision():
    policy = Recorder()
    rows = []

    def snapshots():
        yield FIRST
        # A streaming implementation must finish processing this row before requesting another.
        assert len(rows) == len(policy.states) == 1
        yield LOW
        assert rows[-1]["inventory"] == 1
        yield HIGH

    summary = replay(snapshots(), policy, CONFIG, on_step=rows.append)
    np.testing.assert_allclose(
        policy.states,
        [
            [0.49, 0.02, 0, 1, 0, -0.5],
            [0.45, 0.02, 0.5, 0.5, -0.04, 0],
            [0.53, 0.02, 0, 0, 0.08, -0.5],
        ],
        atol=1e-7,
    )
    assert all(state.dtype == np.float32 for state in policy.states)
    assert [r["fill_price"] for r in rows] == [None, 0.48, 0.46]
    assert [r["fill_quantity"] for r in rows] == [0, 1, -1]
    assert [r["pnl"] for r in rows] == pytest.approx([0, -0.032, -0.024])
    assert summary["fees"] == pytest.approx(0.004)
    assert summary["cash"] == pytest.approx(-0.024)
    assert summary["risk_cost"] == pytest.approx(0.01)
    assert sum(r["reward"] for r in rows) == pytest.approx(summary["reward"])
    assert summary["reward"] == pytest.approx(-0.034)


def test_policy_cannot_see_resolution_or_tape_length():
    traces = []
    for tail, settlement in [([], 0), ([HIGH], 1)]:
        rows = []
        replay([FIRST, LOW, *tail], Recorder(), CONFIG, settlement=settlement, on_step=rows.append)
        traces.append(rows)
    assert traces[0] == traces[1][:2]


@pytest.mark.parametrize(
    ("side", "settlement", "inventory", "cash", "marked", "final"),
    [
        (LOW, None, 1, -0.482, -0.032, -0.032),
        (LOW, 1, 1, -0.482, -0.032, 0.518),
        (LOW, 0, 1, -0.482, -0.032, -0.482),
        (HIGH, None, -1, 0.498, -0.032, -0.032),
        (HIGH, 1, -1, 0.498, -0.032, -0.502),
        (HIGH, 0, -1, 0.498, -0.032, 0.498),
    ],
)
def test_settlement_or_mark_for_both_sides(side, settlement, inventory, cash, marked, final):
    result = replay([FIRST, side], Recorder(), CONFIG, settlement=settlement)
    assert result["inventory_before_close"] == inventory
    assert result["inventory"] == (inventory if settlement is None else 0)
    assert result["cash"] == pytest.approx(cash if settlement is None else final)
    assert result["mark_to_market_pnl"] == pytest.approx(marked)
    assert result["pnl"] == pytest.approx(final)
    assert result["reward"] == pytest.approx(final - 0.01)


def test_uses_next_opposite_size_and_respects_inventory_caps_for_whole_orders():
    config = replace(CONFIG, order_size=2)
    rows = []
    result = replay(
        [FIRST, LOW, replace(LOW, timestamp_ms=2500, bid=0.39, ask=0.41), HIGH],
        Recorder(),
        config,
        on_step=rows.append,
    )
    assert rows[1]["fill_quantity"] == 2
    assert rows[1]["quote_bid"] is None
    assert rows[2]["fill_quantity"] == 0
    assert rows[3]["status"] == "insufficient_size"
    assert result["insufficient_size"] == 1
    assert result["inventory"] == result["max_abs_inventory"] == 2
    assert result["filled_shares"] == 2
    assert result["fees"] == pytest.approx(0.004)
    assert result["risk_cost"] == pytest.approx(3 * 0.01 * 2**2)


@pytest.mark.parametrize(
    ("second", "status"),
    [
        (replace(LOW, ask=FIRST.bid), "touch"),
        (replace(HIGH, bid=FIRST.ask), "touch"),
        (replace(LOW, ask_size=0.99), "insufficient_size"),
        (replace(HIGH, bid_size=0.99), "insufficient_size"),
        (replace(LOW, source_ms=FIRST.timestamp_ms), "pre_quote_cross"),
        (replace(LOW, tick_size=0.001), "tick_change"),
        (replace(LOW, timestamp_ms=61_001), "gap"),
    ],
)
def test_ambiguous_events_cannot_fill(second, status):
    rows = []
    result = replay([FIRST, second], Recorder(), CONFIG, on_step=rows.append)
    assert rows[-1]["status"] == status
    assert result["fills"] == 0


def test_recovers_after_gap_without_fabricating_one_step_return():
    policy = Recorder()
    result = replay(
        [FIRST, replace(HIGH, timestamp_ms=2500), replace(LOW, timestamp_ms=3500)],
        policy,
        CONFIG,
        max_gap_ms=1000,
    )
    assert result["gaps"] == 1
    assert result["fills"] == 1
    assert policy.states[1][4] == 0
    assert policy.states[2][4] == pytest.approx(-0.08)


def test_stale_books_cancel_quotes_and_preserve_mark_but_inventory_risk_continues():
    policy = Recorder()
    rows = []
    result = replay(
        [FIRST, LOW, replace(HIGH, source_ms=2400)],
        policy,
        CONFIG,
        max_age_ms=500,
        on_step=rows.append,
    )
    assert result["stale"] == 1
    assert result["status"] == "stale_end"
    assert result["last_timestamp_ms"] == 3000
    assert result["decisions"] == 2
    assert result["mark"] == pytest.approx(0.45)
    assert result["mark_timestamp_ms"] == 2000
    assert result["inventory"] == 1
    assert result["risk_cost"] == pytest.approx(0.02)
    assert rows[-1]["action"] is None
    assert rows[-1]["quote_ask"] is rows[-1]["quote_bid"] is None
    assert rows[-1]["reward"] == pytest.approx(-0.01)


def test_regressing_source_skips_and_invalidates_previous_quotes():
    policy = Recorder()
    result = replay(
        [replace(FIRST, source_ms=900), replace(LOW, source_ms=899), HIGH],
        policy,
        CONFIG,
    )
    assert result["fills"] == 0
    assert result["stale"] == 1
    assert len(policy.states) == 2
    assert policy.states[1][4] == 0


def test_all_stale_has_no_mark_or_trading():
    result = replay([replace(FIRST, source_ms=900)], Recorder(), CONFIG, max_age_ms=99)
    assert result["status"] == "all_stale"
    assert result["mark"] is None
    assert result["stale"] == 1
    assert result["decisions"] == result["quotes"] == result["fills"] == 0
    assert result["pnl"] == 0


def test_identical_books_with_changing_source_are_never_fills():
    books = [replace(FIRST, timestamp_ms=i + 1, source_ms=i) for i in range(10)]
    policy = Recorder()
    result = replay(books, policy, CONFIG)
    assert result["status"] == "ok"
    assert result["fills"] == result["touches"] == result["stale"] == 0
    assert all(obs[4] == 0 for obs in policy.states)
    assert [obs[3] for obs in policy.states] == [1, 0.5] + [0] * 8


@pytest.mark.parametrize(
    ("source", "latency", "fills"),
    [(1100, 100, 0), (1101, 100, 1), (None, 1000, 0), (None, 999, 1)],
)
def test_latency_uses_source_time_and_falls_back_to_receipt_time(source, latency, fills):
    books = [FIRST, replace(LOW, source_ms=source)]
    result = replay(books, Recorder(), CONFIG, latency_ms=latency)
    assert result["fills"] == fills
    assert result["latency_crosses"] == 1 - fills
    assert result["unknown_source"] == 1 + int(source is None)


def test_example_is_deterministic_and_keeps_processing_after_policy_horizon():
    rows = []
    result = replay(
        read_books(TAPE),
        baseline("fixed"),
        MarketConfig(steps=1),
        on_step=rows.append,
    )
    assert result["snapshots"] == len(rows) == 12
    assert result["buy_fills"] == 3
    assert result["sell_fills"] == 2
    assert result["touches"] == 2
    assert result["insufficient_size"] == 1
    assert result["inventory"] == 1
    assert result["cash"] == pytest.approx(-0.44)
    assert result["pnl"] == pytest.approx(-0.05)
    assert result["reward"] == pytest.approx(-0.0515)
    assert replay(read_books(TAPE), baseline("idle"), CONFIG)["quotes"] == 0
    json.dumps([result, rows], allow_nan=False)


def test_millisecond_ordering_and_single_asset():
    for bad in (FIRST, replace(LOW, timestamp_ms=999), replace(LOW, token_id="no")):
        with pytest.raises(ValueError, match="increasing|token_id"):
            replay([FIRST, bad], Recorder(), CONFIG)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("token_id", ""),
        ("token_id", 55),
        ("timestamp_ms", -1),
        ("timestamp_ms", 123.0),
        ("source_ms", True),
        ("source_ms", 1001),
        ("bid", 0.51),
        ("ask", 1),
        ("bid", 0.481),
        ("bid_size", float("inf")),
        ("ask_size", float("nan")),
        ("bid_size", -1),
        ("tick_size", "0.01"),
        ("tick_size", 0),
        ("tick_size", True),
    ],
)
def test_invalid_snapshots(key, value):
    with pytest.raises(ValueError):
        validate_snapshot(replace(FIRST, **{key: value}))


def test_read_books_reports_line_number_and_preserves_streaming(tmp_path):
    path = tmp_path / "bad.jsonl"
    for line in ("[]", "{", '{"ask":0.5}', json.dumps(asdict(FIRST))):
        path.write_text(json.dumps(asdict(FIRST)) + "\n\n" + line, encoding="utf-8")
        stream = read_books(path)
        assert next(stream) == FIRST
        with pytest.raises(ValueError, match="bad.jsonl:3:"):
            next(stream)


def test_engine_rejects_invalid_transitions_and_options():
    for kwargs in ({"max_gap_ms": 0}, {"max_age_ms": -1}, {"latency_ms": -1}):
        with pytest.raises(ValueError):
            ReplayEngine(Recorder(), CONFIG, **kwargs)
    engine = ReplayEngine(Recorder(), CONFIG)
    with pytest.raises(ValueError, match="empty"):
        engine.finish()
    engine.observe(FIRST)
    for outcome in (-1, 2, 1.0, True):
        with pytest.raises(ValueError, match="settlement"):
            engine.finish(outcome)
    assert engine.finish()["fills"] == 0
    with pytest.raises(ValueError, match="finish"):
        engine.observe(LOW)
    with pytest.raises(ValueError, match="finish"):
        engine.finish()


def test_archive_clock_accumulates_time_and_inventory_across_gaps():
    policy = Recorder()
    books = [FIRST, LOW, replace(HIGH, timestamp_ms=9000, gap_before=True)]
    result = replay(books, policy, CONFIG, session_ms=(0, 10000))
    np.testing.assert_allclose([state[3] for state in policy.states], [0.9, 0.8, 0.1])
    assert policy.states[-1][4] == 0
    assert result["gaps"] == 1 and result["fills"] == 1
    assert result["inventory"] == 1 and result["decisions_past_horizon"] == 0


@pytest.mark.parametrize("session", [(0, 0), (-1, 10), (1001, 2000), (0, 1000), (0, 1000.5), (1,)])
def test_require_valid_declared_session(session):
    with pytest.raises(ValueError, match="session_ms"):
        replay([FIRST], Recorder(), CONFIG, session_ms=session)
