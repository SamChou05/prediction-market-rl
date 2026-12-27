from dataclasses import replace
from importlib import import_module
from pathlib import Path

from pmrl.agents import baseline
from pmrl.flow import Frame, Trade
from pmrl.prints import print_replay
from pmrl.spec import BookSnapshot, MarketConfig


def _test_fill(frames, rule="through"):
    return print_replay(
        frames, baseline("fixed"), MarketConfig(), session_ms=(0, 3000), rule=rule, latency_ms=250
    )["fills"]


def test_cap_preserves_local_time_and_rejects_late_or_delayed_evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    cap_forward_stamps = import_module("experiments.clock_check").cap_forward_stamps
    first = Frame(1000, BookSnapshot(1000, "up", 0.48, 0.50, 2, 2), (), False, 990, 989)
    trades = (Trade(1998, 2004, 0.47, 1, "SELL"), Trade(1998, 1100, 0.47, 1, "SELL"))
    end = Frame(2000, BookSnapshot(2000, "up", 0.45, 0.46, 2, 2), trades, False, 1999, 2005)
    adjusted = cap_forward_stamps(end)
    assert end.book_source_ms == 2005 and adjusted.book_source_ms == 1999
    assert [t.source_ms for t in adjusted.trades] == [1998, 1100]
    for rule in ("through", "snapshot"):
        assert _test_fill([first, end], rule) == 0
        assert _test_fill([first, adjusted], rule) == 1
    assert _test_fill([first, replace(adjusted, trades=adjusted.trades[1:])]) == 0
    pre = replace(trades[0], received_ms=1240)
    late = replace(trades[0], received_ms=2001)
    for trade in (pre, late):
        assert _test_fill([first, cap_forward_stamps(replace(end, trades=(trade,)))]) == 0
