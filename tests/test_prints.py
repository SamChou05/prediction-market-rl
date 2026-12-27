"""Hand-checkable interval examples. These tapes never contact an exchange."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pmrl.agents.baselines import Constant
from pmrl.flow import Frame, Trade
from pmrl.prints import print_replay
from pmrl.spec import Action, BookSnapshot, MarketConfig

CONFIG = MarketConfig(order_size=2, max_inventory=4, fee=0.005, risk_penalty=0.001)
SESSION = (0, 10_000)
FIXED = Constant(Action.JOIN)


def frame(t, *prints, bid=0.48, ask=0.50, tick=0.01, gap=False):
    book = BookSnapshot(t, "up", bid, ask, 3, 4, tick)
    return Frame(t, book, tuple(prints), gap, t - 20, t - 40)


def sell(size, price=0.48, received=1500, source=None):
    return Trade(received, received - 20 if source is None else source, price, size, "SELL")


def run(*frames, policy=FIXED, **kwargs):
    return print_replay(frames, policy, CONFIG, session_ms=SESSION, **kwargs)


def test_queue_requires_prior_visible_depth_then_our_whole_order():
    rows = []
    trades = (sell(2), sell(2.9), sell(0.1))
    first = frame(1000)
    second = frame(2000, *trades)
    # A smaller displayed queue at the end of this interval cannot help the old order.
    thin = replace(second, book=replace(second.book, bid_size=0.1))
    short = run(first, replace(thin, trades=trades[:-1]))
    assert short["fills"] == 0 and short["underfilled_sides"] == 1

    result = run(first, thin, settlement=1, on_step=rows.append)
    assert result["eligible_prints"] == result["touches"] == 3
    assert result["buy_fills"] == result["touch_assisted_fills"] == 1
    assert result["through_fills"] == result["sell_fills"] == 0
    assert rows[1]["fills"][0]["price"] == 0.48
    assert rows[1]["cash"] == pytest.approx(-0.97)
    assert rows[1]["fees"] == pytest.approx(0.01)
    assert rows[1]["reward"] == pytest.approx(0.006)
    assert result["mark_to_market_pnl"] == pytest.approx(0.01)
    assert result["inventory_before_close"] == result["fill_quantity"] == 2
    assert result["inventory"] == 0
    assert result["settled_pnl"] == result["cash"] == pytest.approx(1.03)
    assert result["reward"] == pytest.approx(1.026)
    json.dumps([result, rows], allow_nan=False)


@pytest.mark.parametrize(
    ("rule", "volume", "fills"),
    [
        ("front", 1.999, 0),
        ("front", 2, 1),
        ("queue", 2, 0),
        ("queue", 5, 1),
        ("through", 50, 0),
    ],
)
def test_equality_scenarios(rule, volume, fills):
    result = run(frame(1000), frame(2000, sell(volume)), rule=rule)
    assert result["fills"] == fills
    assert result["touches"] == 1
    assert result["settled_pnl"] is None
    assert result["pnl"] == result["mark_to_market_pnl"]


def test_fractional_through_prints_and_queue_can_combine_but_expire_each_interval():
    first = frame(1000)
    mixed = frame(2000, sell(4), sell(0.9, 0.47), sell(0.1, 0.46))
    result = run(first, mixed)
    assert result["touch_assisted_fills"] == 1
    strict = run(first, mixed, frame(3000, sell(1.9, 0.45, 2700)), rule="through")
    assert strict["fills"] == 0 and strict["underfilled_sides"] == 2
    assert strict["drop_reasons"] == {"touch_excluded": 1}
    exact = frame(2000, sell(1.1, 0.45), sell(0.9, 0.44))
    assert run(first, exact, rule="through")["through_fills"] == 1


def test_deeper_quote_has_no_known_queue_and_needs_through_in_queue_mode():
    policy = Constant(Action.WIDE)
    first = frame(1000)
    touch = frame(2000, sell(100, 0.47))
    through = frame(2000, sell(2, 0.46))
    assert run(first, touch, policy=policy)["drop_reasons"] == {"unknown_queue": 1}
    assert run(first, touch, rule="front", policy=policy)["fills"] == 1
    assert run(first, through, policy=policy)["cash"] == pytest.approx(-0.95)


def test_two_sides_both_pay_fees_and_each_can_fill_only_once():
    rows = []
    prints = (Trade(1400, 1399, 0.52, 2, "BUY"), sell(10, 0.45), sell(10, 0.47))
    result = run(frame(1000), frame(2000, *prints), rule="through", on_step=rows.append)
    assert result["fills"] == result["through_fills"] == 2
    assert result["buy_fills"] == result["sell_fills"] == 1
    assert result["filled_shares"] == 4 and result["fill_quantity"] == 0
    assert result["fees"] == pytest.approx(0.02)
    assert result["cash"] == result["pnl"] == pytest.approx(0.02)
    assert result["max_abs_inventory"] == 2
    assert result["drop_reasons"] == {"already_filled": 1}
    assert [f["quantity"] for f in rows[-1]["fills"]] == [-2, 2]
    assert [f["price"] for f in rows[-1]["fills"]] == [0.50, 0.48]


def test_aggressor_buy_consumes_ask_queue_and_short_settles_at_one():
    buy = Trade(1700, 1600, 0.50, 5.9, "BUY")
    assert run(frame(1000), frame(2000, buy))["fills"] == 0
    result = run(frame(1000), frame(2000, replace(buy, size=6)), settlement=1)
    assert result["inventory_before_close"] == -2
    assert result["settled_pnl"] == pytest.approx(-1.01)


def test_print_clocks_are_checked_even_without_a_quote():
    prints = (
        sell(2, received=1000),
        sell(2, received=1250),
        sell(2, received=1300, source=1250),
        sell(2, received=1400, source=2001),
        sell(2, received=1500, source=1501),
        sell(2, received=2001, source=1800),
    )
    result = run(frame(1000), frame(2000, *prints), policy=Constant(Action.IDLE))
    assert result["drop_reasons"] == {
        "outside_interval": 1,
        "receipt_before_activation": 1,
        "source_before_activation": 1,
        "future_source": 1,
        "no_quote": 1,
        "future_receipt": 1,
    }
    assert result["future_source_prints"] == result["future_receipt_prints"] == 1
    assert result["source_ahead_of_receipt"] == 2
    assert result["prints"] == result["dropped_prints"] == 6
    assert result["eligible_prints"] == 0


def test_no_lookahead_streaming_and_no_policy_access_to_outcome():
    class Policy:
        def __init__(self):
            self.states = []

        def act(self, observation):
            self.states.append(observation)
            return Action.JOIN

    rows, policy = [], Policy()

    def stream():
        yield frame(1000, sell(8, received=900))
        assert len(rows) == len(policy.states) == 1
        yield frame(2000, sell(5, received=2000), bid=0.40, ask=0.42)
        assert rows[-1]["inventory"] == 2

    result = print_replay(stream(), policy, CONFIG, session_ms=SESSION, on_step=rows.append)
    assert result["drop_reasons"] == {"first_frame": 1}
    assert rows[1]["fills"][0]["price"] == 0.48
    np.testing.assert_allclose(policy.states[1][:5], [0.41, 0.02, 0.5, 0.8, -0.08])
    prefix = []
    run(frame(1000, sell(8, received=900)), frame(2000), settlement=1, on_step=prefix.append)
    assert prefix[0] == rows[0]
    assert all("settlement" not in row for row in rows)


@pytest.mark.parametrize(
    "bad",
    [
        frame(2000, sell(5), gap=True),
        replace(frame(2000, sell(5)), book=None),
        replace(frame(2000, sell(5)), book_source_ms=0),
        frame(2000, sell(5), tick=0.001),
        frame(2501, sell(5)),
    ],
)
def test_no_execution_across_breaks_and_price_change_feature_resets(bad):
    states = []

    class Recorder:
        def act(self, observation):
            states.append(observation)
            return Action.JOIN

    second = replace(bad, book=replace(bad.book, bid=0.40) if bad.book else None)
    result = run(frame(1000), second, policy=Recorder(), max_book_age_ms=1500)
    assert result["eligible_quotes"] == result["fills"] == 0
    assert all(state[4] == 0 for state in states)


def test_cannot_fill_on_recovery_after_missing_book_or_across_inventory_cap():
    rows = []
    frames = (
        frame(1000),
        Frame(2000, None, ()),
        frame(3000, sell(5, received=2600)),
        frame(4000, sell(5, received=3600)),
        frame(5000, sell(5, received=4600)),
        frame(6000, sell(5, received=5600)),
        Frame(7000, None, ()),
    )
    result = run(*frames, on_step=rows.append)
    assert rows[2]["status"] == "resume" and rows[2]["inventory"] == 0
    assert rows[4]["quote_bid"] is None
    assert result["fills"] == 2
    assert result["missing_books"] == 2
    assert result["inventory"] == result["max_abs_inventory"] == CONFIG.max_inventory
    assert result["status"] == "stale_end"
    assert result["mark_timestamp_ms"] == 6000
    assert sum(r["reward"] for r in rows) == pytest.approx(result["reward"])


@pytest.mark.parametrize(
    ("received", "source", "event"),
    [
        (None, None, "missing_time"),
        (1000, 995, "no_update"),
        (1300, 1000, "pre_quote_source"),
        (1300, 1250, "before_activation"),
        (1250, 1260, "before_activation"),
        (1900, 2010, "future_stamp"),
        (1300, 1251, "fill"),
    ],
)
def test_snapshot_requires_two_fresh_clocks(received, source, event):
    second = replace(
        frame(2000, sell(5), bid=0.41, ask=0.43),
        book_received_ms=received,
        book_source_ms=source,
    )
    result = run(frame(1000), second, rule="snapshot")
    assert result["decisions"] == 2
    assert result["snapshot_events"] == {event: 1}
    assert result["fills"] == int(event == "fill")
    assert result["future_books"] == int(event == "future_stamp")
    assert result["drop_reasons"] == {"snapshot_only": 1}


def test_snapshot_requires_depth_and_strict_move_even_with_large_matching_print():
    thin = frame(2000, sell(100), bid=0.41, ask=0.43)
    thin = replace(thin, book=replace(thin.book, ask_size=1.99))
    touch = frame(2000, sell(100), bid=0.46, ask=0.48)
    assert run(frame(1000), thin, rule="snapshot")["snapshot_events"] == {"insufficient_size": 1}
    assert run(frame(1000), touch, rule="snapshot")["snapshot_events"] == {"touch": 1}
    assert run(frame(1000), touch, rule="snapshot")["fills"] == 0


def test_bad_prices_sides_and_receipt_order_are_excluded():
    trades = (
        sell(2, 0.469, received=1400),
        sell(2, 0.49),
        sell(2, 0.47, received=1450),
        sell(float("inf")),
        replace(sell(2), side="bad"),
    )
    result = run(frame(1000), frame(2000, *trades))
    assert result["fills"] == 0
    assert result["drop_reasons"] == {
        "off_grid": 1,
        "miss": 1,
        "receipt_regression": 1,
        "invalid_price_or_size": 1,
        "invalid_side": 1,
    }


def test_structural_errors_stop_replay():
    other = replace(frame(2000), book=replace(frame(2000).book, token_id="down"))
    bad_time = replace(frame(2000), timestamp_ms=2100)
    for bad in (other, bad_time, frame(1000), frame(10_000)):
        with pytest.raises(ValueError):
            run(frame(1000), bad)
    with pytest.raises(ValueError, match="empty"):
        run()
    for kwargs in ({"rule": "bad"}, {"latency_ms": -1}, {"settlement": True}, {"max_gap_ms": 0}):
        with pytest.raises(ValueError):
            run(frame(1000), **kwargs)
    assert run(Frame(1000, None, ()))["status"] == "no_usable_book"


def test_collector_tape_round_trip_has_matching_decision_coverage(tmp_path):
    from dataclasses import asdict

    from pmrl.stream import read_frames

    frames = [
        frame(1000),
        frame(2000, sell(5), bid=0.40, ask=0.42),
        replace(frame(3000), book_source_ms=3010),
    ]
    path = tmp_path / "frames.jsonl"
    with path.open("w") as stream:
        for item in frames:
            data = asdict(item)
            data["book"]["token_id"] = "42"
            stream.write(json.dumps(data) + "\n")
    fills = []
    for rule in ("snapshot", "through", "queue", "front"):
        result = print_replay(read_frames(path), FIXED, CONFIG, session_ms=SESSION, rule=rule)
        assert result["decisions"] == 3
        assert result["usable_intervals"] == 2
        assert result["future_books"] == 1
        assert result["token_id"] == "42"
        fills.append(result["fills"])
    assert fills == [1, 0, 1, 1]
