import json
from copy import deepcopy
from math import inf, nan

import pytest

from pmrl.desk_cost import quote, size_ladder

BOOK = {
    "bids": [[0.40, 3], [0.25, 4]],
    "asks": [[0.50, 2], [0.70, 5]],
    "min_size": 5,
    "tick": 0.01,
}


def test_per_level_fee_and_spread_impact_are_separate():
    book = deepcopy(BOOK)
    result = quote(book, 5, 0.10, 0.80)
    assert book == BOOK
    # Buy 2 at .50 and 3 at .70. Sell 3 at .40 and 2 at .25.
    assert result == {
        "shares": 5,
        "bid": 0.40,
        "ask": 0.50,
        "spread": 0.10,
        "minimum": 5,
        "buy": {
            "filled": 5,
            "complete": True,
            "vwap": 0.62,
            "worst": 0.70,
            "fee": 0.113,
            "cash": 3.213,
            "impact": 0.12,
            "levels": 2,
        },
        "sell": {
            "filled": 5,
            "complete": True,
            "vwap": 0.34,
            "worst": 0.25,
            "fee": 0.1095,
            "cash": 1.5905,
            "impact": 0.06,
            "levels": 2,
        },
        "breakeven": 0.6426,
        "roundtrip_loss": 1.6225,
        "expected_pnl": 0.787,
        "probability": 0.80,
        "fee_rate": 0.10,
    }
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_fractional_depth_and_subcent_fees_are_not_rounded_per_level():
    book = {"tick": 0.01, "min_size": 1, "asks": [[i / 100, 0.1] for i in range(51, 61)]}
    buy = quote(book, 1, 0.0001)["buy"]
    assert buy["complete"] and buy["filled"] == 1 and buy["levels"] == 10
    assert buy["vwap"] == 0.555
    assert buy["fee"] == pytest.approx(0.000024615)
    assert buy["cash"] == pytest.approx(0.555024615)
    book["asks"][-1][1] = 0.099999999999
    short = quote(book, 1, 0.0001)["buy"]
    assert not short["complete"] and short["cash"] is None


@pytest.mark.parametrize("bids", [[], [[0.4, 2]]])
def test_missing_or_thin_bid_preserves_entry_estimate(bids):
    result = quote({**BOOK, "bids": bids}, 5, 0, 1)
    assert result["expected_pnl"] == 1.9 and result["breakeven"] == 0.62
    assert result["roundtrip_loss"] is None
    sell = result["sell"]
    assert not sell["complete"] and sell["cash"] is None
    assert sell["filled"] == (2 if bids else 0)
    assert sell["fee"] == (0 if bids else None)
    if not bids:
        assert result["bid"] is result["spread"] is sell["impact"] is None


def test_partial_buy_does_not_score_the_whole_order():
    result = quote({**BOOK, "asks": [[0.5, 2.5]]}, 5, 0.10, 0.8)
    buy = result["buy"]
    assert not buy["complete"] and buy["filled"] == 2.5 and buy["levels"] == 1
    assert buy["fee"] == 0.0625 and buy["vwap"] == buy["worst"] == 0.5
    assert buy["impact"] == 0 and result["sell"]["cash"] == 1.5905
    assert buy["cash"] is result["breakeven"] is result["expected_pnl"] is None
    assert result["roundtrip_loss"] is None


def test_exact_first_level_and_missing_asks():
    book = {**BOOK, "min_size": 2}
    result = quote(book, 2, 0.10, 0.525)
    assert result["expected_pnl"] == 0
    assert result["probability"] == result["breakeven"]
    assert result["buy"]["levels"] == 1 and result["buy"]["impact"] == 0
    assert result["sell"]["levels"] == 1 and result["sell"]["impact"] == 0
    one_sided = quote({**book, "asks": []}, 2, 0.10, 0.525)
    assert one_sided["sell"] == result["sell"]
    assert one_sided["ask"] is one_sided["spread"] is one_sided["buy"]["cash"] is None
    assert one_sided["expected_pnl"] is one_sided["roundtrip_loss"] is None


def test_no_depth_and_below_minimum_block_both_legs():
    for book in (BOOK, {"tick": 0.01, "min_size": 1}):
        result = quote(book, 4, 0, 0)
        for side in ("buy", "sell"):
            leg = result[side]
            assert not leg["complete"] and leg["filled"] == leg["levels"] == 0
            assert leg["cash"] is leg["fee"] is leg["impact"] is leg["vwap"] is None
        assert result["minimum"] == book["min_size"]
        assert result["expected_pnl"] is result["breakeven"] is result["roundtrip_loss"] is None


def test_unknown_fee_differs_from_zero_and_no_personal_probability():
    unknown = quote(BOOK, 5, None, 0.8)
    for leg in (unknown["buy"], unknown["sell"]):
        assert leg["complete"] and leg["vwap"] and leg["fee"] is leg["cash"] is None
    assert unknown["fee_rate"] is unknown["breakeven"] is unknown["expected_pnl"] is None
    assert unknown["roundtrip_loss"] is None
    free = quote(BOOK, 5, 0)
    assert free["probability"] is free["expected_pnl"] is None
    assert free["roundtrip_loss"] == 1.40
    assert quote(BOOK, 5, 0, 0)["expected_pnl"] == -3.1
    assert quote(BOOK, 1_000_000, 0)["buy"]["filled"] == 7


@pytest.mark.parametrize("bad", [None, "5", True, 5.0, 0, -1, 1_000_001])
def test_invalid_shares(bad):
    with pytest.raises(ValueError, match="shares"):
        quote(BOOK, bad, 0)


@pytest.mark.parametrize("bad", [-0.01, 1.01, True, "0.5", nan, inf])
def test_invalid_fee_or_probability(bad):
    with pytest.raises(ValueError, match="fee_rate"):
        quote(BOOK, 5, bad)
    with pytest.raises(ValueError, match="probability"):
        quote(BOOK, 5, 0, bad)


@pytest.mark.parametrize(
    "change",
    [
        {"min_size": 0},
        {"tick": None},
        {"tick": 0},
        {"asks": {}},
        {"bids": [[0.3]]},
        {"asks": [[nan, 1]]},
        {"bids": [[0, 8]]},
        {"asks": [[1, 1]]},
        {"asks": [[0.505, 1]]},
        {"bids": [[0.4, True]]},
        {"asks": [[0.5, 8], [0.7, inf]]},
        {"asks": [[0.5, -1]]},
        {"asks": [[0.5, 0]]},
        {"asks": [[0.6, 1], [0.5, 3]]},
        {"bids": [[0.2, 2], [0.30, 1]]},
        {"bids": [[0.2, 2], [0.20, 1]]},
        {"asks": [[0.4, 1]]},
        {"bids": [[0.8, 1]]},
    ],
)
def test_reject_bad_books_even_beyond_walk(change):
    with pytest.raises(ValueError):
        quote({**BOOK, **change}, 5, 0.1)
    with pytest.raises(ValueError):
        size_ladder({**BOOK, **change}, 0.1)


def test_ladder_walks_same_snapshot_independently_without_spending_depth():
    book = {**BOOK, "bids": [], "asks": [[0.50, 100], [0.70, 950.5]]}
    original = deepcopy(book)
    rows = size_ladder(book, 0.10)
    assert book == original
    assert rows == [
        {"shares": 5, "cost": 2.625, "breakeven": 0.525, "filled": 5.0},
        {"shares": 100, "cost": 52.5, "breakeven": 0.525, "filled": 100.0},
        {"shares": 1000, "cost": 701.4, "breakeven": 0.7014, "filled": 1000.0},
        {"shares": 10_000, "cost": None, "breakeven": None, "filled": 1050.5},
    ]
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    for row in rows:
        assert type(row["shares"]) is int and type(row["filled"]) is float
        single = quote(book, row["shares"], 0.10)
        assert row["cost"] == single["buy"]["cash"]
        assert row["breakeven"] == single["breakeven"]


@pytest.mark.parametrize(
    "minimum,sizes",
    [
        (0.1, [1, 100, 1000, 10_000]),
        (99.5, [100, 1000, 10_000]),
        (100.1, [101, 1000, 10_000]),
        (1000, [1000, 10_000]),
        (10_000, [10_000]),
        (999_999.9, [1_000_000]),
        (1_000_000.1, []),
    ],
)
def test_ladder_rounds_minimum_up_and_deduplicates(minimum, sizes):
    rows = size_ladder({**BOOK, "min_size": minimum}, 0)
    assert [row["shares"] for row in rows] == sizes


def test_ladder_unknown_fee_empty_asks_and_invalid_rate():
    unknown = size_ladder(BOOK, None)
    assert [row["filled"] for row in unknown] == [5, 7, 7, 7]
    assert all(row["cost"] is row["breakeven"] is None for row in unknown)
    empty = size_ladder({**BOOK, "asks": []}, 0)
    assert all(row["filled"] == 0 and row["cost"] is row["breakeven"] is None for row in empty)
    with pytest.raises(ValueError, match="fee_rate"):
        size_ladder(BOOK, nan)
