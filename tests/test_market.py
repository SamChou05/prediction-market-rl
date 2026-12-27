from dataclasses import replace

import numpy as np
import pytest

from pmrl.market import Ledger, observe, quotes
from pmrl.spec import Action, BookSnapshot, MarketConfig

BOOK = BookSnapshot(0, "yes", 0.49, 0.51, 3.0, 1.0)
CONFIG = MarketConfig()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"steps": 1.5},
        {"max_inventory": -1},
        {"order_size": 0},
        {"order_size": 6, "max_inventory": 5},
        {"fee": -0.01},
        {"risk_penalty": float("nan")},
        {"volatility": float("inf")},
        {"initial_probability": 0},
        {"initial_probability": 1},
        {"adverse_selection": 1.01},
        {"arrival_rate": -0.1},
        {"tick_size": 0},
        {"tick_size": 0.5},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        MarketConfig(**kwargs)


def test_observation_order_and_scaling():
    observation = observe(BOOK, -2, 0.75, 0.53, CONFIG)
    assert observation.dtype == np.float32
    np.testing.assert_allclose(observation, [0.50, 0.02, -0.4, 0.75, -0.03, 0.5])
    empty = replace(BOOK, bid_size=0, ask_size=0)
    assert observe(empty, 0, 1, 0.5, CONFIG)[-1] == 0


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (Action.IDLE, (None, None)),
        (Action.JOIN, (0.49, 0.51)),
        (Action.WIDE, (0.48, 0.52)),
        (Action.BID, (0.49, None)),
        (Action.ASK, (None, 0.51)),
        (Action.LEAN_BUY, (0.49, 0.52)),
        (Action.LEAN_SELL, (0.48, 0.51)),
    ],
)
def test_quote_actions(action, expected):
    assert quotes(action, BOOK, 0, CONFIG) == expected


def test_quotes_check_whole_order_size():
    config = replace(CONFIG, order_size=2)
    assert quotes(Action.JOIN, BOOK, 4, config) == (None, 0.51)
    assert quotes(Action.JOIN, BOOK, -4, config) == (0.49, None)
    assert quotes(Action.JOIN, BOOK, 3, config) == (0.49, 0.51)


def test_quotes_snap_outward_on_current_book_tick_and_skip_endpoints():
    book = replace(BOOK, bid=0.2901, ask=0.3101, tick_size=0.001)
    assert quotes(Action.JOIN, book, 0, CONFIG) == (0.29, 0.311)
    assert quotes(Action.WIDE, book, 0, CONFIG) == (0.289, 0.312)
    book = replace(BOOK, bid=0.01, ask=0.99)
    assert quotes(Action.WIDE, book, 0, CONFIG) == (None, None)
    with pytest.raises(ValueError):
        quotes(Action.JOIN, replace(BOOK, bid=0.55), 0, CONFIG)


def test_fees_and_marking_for_a_round_trip():
    ledger = Ledger()
    ledger.fill(+2, 0.49, 0.001)
    assert ledger.inventory == 2
    assert ledger.cash == pytest.approx(-0.982)
    assert ledger.equity(0.50) == pytest.approx(0.018)
    ledger.fill(-2, 0.51, 0.001)
    assert ledger.inventory == 0
    assert ledger.fees == pytest.approx(0.004)
    assert ledger.equity(0.99) == pytest.approx(0.036)


@pytest.mark.parametrize(
    ("quantity", "outcome", "net"),
    [(1, 1, 0.59), (1, 0, -0.41), (-1, 1, -0.61), (-1, 0, 0.39)],
)
def test_signed_settlement(quantity, outcome, net):
    ledger = Ledger()
    ledger.fill(quantity, 0.40, 0.01)
    assert ledger.settle(outcome) == pytest.approx(net)
    assert ledger.cash == pytest.approx(net)
    assert ledger.inventory == 0
    assert ledger.fees == 0.01


def test_bad_trade_or_resolution_does_not_mutate_ledger():
    ledger = Ledger()
    for args in [(0, 0.4, 0.0), (1, -0.1, 0.0), (1, 0.4, -0.1)]:
        with pytest.raises(ValueError):
            ledger.fill(*args)
    with pytest.raises(ValueError):
        ledger.settle(0.5)
    assert ledger == Ledger()
