"""Descriptive statistics for filled paper trades on binary outcomes."""

from collections import defaultdict
from math import fsum, isfinite
from statistics import fmean

import numpy as np


def _interval(hours: dict[int, list[float]]) -> list[float] | None:
    """Percentile interval for mean net dollars per trade, conditional on observed hours.

    Resample whole UTC hours, keeping correlated symbols and five-minute windows
    together. The ratio of total net dollars to total fills weights trades equally
    even when hours differ in activity. Dependence across hours is unmodeled.
    """
    n = len(hours)
    if n < 20:
        return None
    ordered = [hours[h] for h in sorted(hours)]
    totals = np.array([fsum(values) for values in ordered])
    counts = np.array([len(values) for values in ordered])
    rng = np.random.default_rng(7301)
    means = np.empty(2000)
    for start in range(0, len(means), 100):
        batch = means[start : start + 100]
        draw = rng.integers(n, size=(len(batch), n))
        batch[:] = totals[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def _check(trade: dict) -> None:
    """Reject malformed fills rather than silently dropping evidence."""
    result = trade.get("result", "missing")
    if result is not None and (type(result) is not int or result not in (0, 1)):
        raise ValueError("expected a binary result or None")
    if type(trade.get("start")) is not int or trade["start"] < 0:
        raise ValueError("expected UTC start in epoch seconds")
    if type(trade.get("shares")) is not int or trade["shares"] < 1:
        raise ValueError("expected a positive whole number of shares")
    for key in ("cost", "fee", "buffer", "probability", "midpoint"):
        value = trade.get(key)
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
        if key in ("probability", "midpoint") and value > 1:
            raise ValueError(f"invalid {key}")


def summary(trades: list[dict]) -> dict:
    """Separate open cost from realized results. Win rate is the selected side's hit rate."""
    settled = []
    open_costs = []
    hours = defaultdict(list)
    for trade in trades:
        _check(trade)
        result = trade["result"]
        if result is None:
            open_costs.append(trade["cost"])
            continue
        settled.append(trade)
        net = result * trade["shares"] - trade["cost"]
        hours[trade["start"] // 3600].append(net)

    n = len(settled)
    cost = fsum(t["cost"] for t in settled)
    fees = fsum(t["fee"] for t in settled)
    buffer = fsum(t["buffer"] for t in settled)
    pnl = fsum(value for values in hours.values() for value in values) if n else None
    return {
        "open": len(open_costs),
        "settled": n,
        "open_cost": fsum(open_costs),
        "pnl": pnl,
        "gross": fsum((pnl, fees, buffer)) if n else None,
        "fees": fees,
        "buffer": buffer,
        "roi": pnl / cost if cost else None,
        "win_rate": fmean(t["result"] for t in settled) if n else None,
        "brier": fmean((t["probability"] - t["result"]) ** 2 for t in settled) if n else None,
        "mid_brier": fmean((t["midpoint"] - t["result"]) ** 2 for t in settled) if n else None,
        "windows": len({t["start"] for t in settled}),
        "hours": len(hours),
        "mean": pnl / n if n else None,
        "ci": _interval(hours),
    }


def trajectory(trades: list[dict]) -> list[dict]:
    """Group by contract start, excluding pending trades. This is not cash over time."""
    windows = defaultdict(list)
    for trade in trades:
        if trade["result"] is not None:
            windows[trade["start"]].append(trade)
    series = []
    gross = net = 0.0
    for start in sorted(windows):
        for t in windows[start]:
            profit = t["shares"] * t["result"] - t["cost"]
            net += profit
            gross += profit + t["fee"] + t["buffer"]
        series.append({"start": start, "net": net, "gross": gross})
    # Bound dashboard payloads on long-running machines, keeping endpoints.
    if len(series) > 360:
        return [series[round(i * (len(series) - 1) / 359)] for i in range(360)]
    return series
