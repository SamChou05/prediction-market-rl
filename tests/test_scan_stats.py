"""Offline checks for paper exposure, selected-side scoring and clustered evidence."""

import json
from copy import deepcopy

import pytest

from pmrl.scan_stats import summary

START = 1_800_000_000  # Exactly on a UTC hour.


def trade(result, **changes):
    return {
        "symbol": "BTC",
        "start": START,
        "shares": 10,
        "probability": 0.8,
        "midpoint": 0.6,
        "cost": 6.25,
        "fee": 0.20,
        "buffer": 0.05,
        "result": result,
        **changes,
    }


@pytest.mark.parametrize("count", [0, 25])
def test_no_settlements_no_performance(count):
    stats = summary([trade(None, start=START + i * 3600) for i in range(count)])
    assert stats["open"] == count and stats["open_cost"] == 6.25 * count
    assert stats["windows"] == stats["hours"] == stats["settled"] == 0
    assert stats["fees"] == stats["buffer"] == 0
    for key in ("pnl", "gross", "roi", "win_rate", "brier", "mid_brier", "ci", "mean"):
        assert stats[key] is None
    assert json.loads(json.dumps(stats, allow_nan=False)) == stats


def test_settled_performance_includes_losses_and_charges_costs_once():
    trades = [
        trade(1),
        trade(0, symbol="ETH", cost=3.25, fee=0.15, buffer=0.1, probability=0.75, midpoint=0.3),
        trade(0, start=START + 300, cost=5.5, fee=0.4, buffer=0.1, probability=0.4, midpoint=0.5),
        trade(None, start=START + 3600, cost=9.1, fee=0.6, buffer=0.5),
    ]
    before = deepcopy(trades)
    stats = summary(trades)
    assert trades == before
    assert stats["settled"] == 3 and stats["windows"] == 2 and stats["hours"] == 1
    assert stats["open"] == 1 and stats["open_cost"] == 9.1
    assert stats["pnl"] == -5 and stats["mean"] == pytest.approx(-5 / 3)
    assert stats["gross"] == -4 and stats["fees"] == 0.75 and stats["buffer"] == 0.25
    assert stats["roi"] == pytest.approx(-5 / 15)
    assert stats["win_rate"] == pytest.approx(1 / 3)
    assert stats["brier"] == pytest.approx((0.2**2 + 0.75**2 + 0.4**2) / 3)
    assert stats["mid_brier"] == pytest.approx((0.4**2 + 0.3**2 + 0.5**2) / 3)


def test_realized_zero_and_perfect_score_are_observations():
    stats = summary(
        [
            trade(0, cost=4, probability=0, midpoint=0),
            trade(1, cost=6, probability=1, midpoint=1, start=START + 300),
        ]
    )
    assert stats["pnl"] == stats["roi"] == stats["mean"] == 0
    assert stats["brier"] == stats["mid_brier"] == 0
    assert stats["gross"] == 0.5


def test_hour_threshold_keeps_windows_and_symbols_in_their_utc_cluster():
    # Losses at the end of each hour offset wins at its beginning. Resampling
    # individual trades or five-minute starts would create artificial variation.
    rows = [
        trade(result, symbol=symbol, cost=5, start=START + day * 86400 + offset)
        for day in range(20)
        for offset, result in [(0, 1), (3300, 0)]
        for symbol in ("BTC", "ETH", "SOL", "XRP")
    ]
    early = summary([*rows[:-8], trade(None, start=START + 19 * 86400)])
    assert early["hours"] == 19 and early["settled"] == 152 and early["ci"] is None
    full = summary(rows)
    assert full["windows"] == 40 and full["hours"] == 20
    assert full["ci"] == [0.0, 0.0]


def test_hour_bootstrap_uses_net_dollars_per_fill_and_is_order_independent():
    # Ten busy hours with three +$2 fills, ten quiet hours with one -$8 fill.
    # Averaging hour means would incorrectly give -$3 instead of -$0.50.
    rows = [
        trade(int(h < 10), symbol=symbol, start=START + h * 3600, cost=8)
        for h in range(20)
        for symbol in (("BTC", "ETH", "SOL") if h < 10 else ("BTC",))
    ]
    stats = summary(rows)
    assert stats["mean"] == -0.5 and stats["win_rate"] == 0.75
    # With seed 7301 the percentile endpoints draw 6 and 15 busy hours.
    assert stats["ci"] == [(6 * 6 - 14 * 8) / (6 * 3 + 14), (15 * 6 - 5 * 8) / (15 * 3 + 5)]
    assert summary(rows[::-1]) == stats


@pytest.mark.parametrize(
    "bad",
    [
        {"result": True},
        {"result": -1},
        {"result": 0.0},
        {"cost": float("nan")},
        {"fee": None},
        {"buffer": -0.1},
        {"midpoint": float("inf")},
        {"probability": 50},
        {"shares": False},
        {"start": None},
    ],
)
def test_malformed_trades_do_not_produce_scores(bad):
    with pytest.raises(ValueError):
        summary([{**trade(0), **bad}])


def test_curve_groups_correlated_entries_orders_time_and_excludes_unresolved():
    from pmrl.scan_stats import trajectory

    one = {"start": 300, "cost": 4.0, "shares": 10, "result": 1, "fee": 0.08, "buffer": 0.02}
    points = trajectory(
        [{**one, "start": 600, "result": 0}, one, {**one, "result": None}, {**one, "result": 0}]
    )
    assert [p["start"] for p in points] == [300, 600]
    assert [p["net"] for p in points] == [2, -2]
    assert [p["gross"] for p in points] == pytest.approx([2.2, -1.7])
    large = trajectory([{**one, "start": i * 300} for i in range(400)])
    assert len(large) == 360 and large[0]["start"] == 0 and large[-1]["net"] == 2400
