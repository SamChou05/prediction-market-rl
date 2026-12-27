"""Estimate the proceeds of selling one open paper position at current public bids."""

import time

import httpx

from pmrl.desk_cost import quote
from pmrl.desk_feed import discover_markets, fetch_book
from pmrl.desk_outcome import _identity


def mark_open(client: httpx.Client, entry: dict) -> dict:
    """Reprice the entire saved holding, keeping the original all-in purchase cost."""
    try:
        saved, index = entry["market"], entry["index"]
        _identity(saved, index)
        token = saved["tokens"][index]
        if entry["book"]["token_id"] != token:
            raise ValueError("Saved book and outcome disagree")
        shares, buy = entry["quote"]["shares"], entry["quote"]["buy"]
        paid = buy["cash"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete saved paper position") from exc
    if (
        type(shares) is not int
        or not 1 <= shares <= 1_000_000
        or type(paid) not in (int, float)
        or not 0 < paid <= shares
        or buy.get("complete", True) is not True
        or buy.get("filled", shares) != shares
    ):
        raise ValueError("Expected a fully priced original purchase")

    [current] = discover_markets(client, limit=1, query=saved["id"])
    if any(
        current[key] != saved[key] for key in ("id", "condition_id", "slug", "outcomes", "tokens")
    ):
        raise ValueError("Current contract differs from the saved position")
    if current["fee_rate"] is None:
        raise ValueError("Current fee schedule is unknown")
    book = fetch_book(client, current, index)
    if book["token_id"] != token:
        raise ValueError("Current book does not match the held outcome")

    now = time.time_ns() // 1_000_000
    received, source = book["received_ms"], book["source_ms"]
    if (
        type(received) is not int
        or type(source) is not int
        or not 0 <= now - received < 30_000
        or now - source >= 60_000
        or source > received + 1_000
    ):
        raise ValueError("Current book is stale or the clocks disagree")

    minimum = max(current["min_size"], book["min_size"])
    if shares < minimum:
        raise ValueError("Position is below the current minimum order size")
    prices = quote({**book, "min_size": minimum}, shares, current["fee_rate"])
    proceeds = prices["sell"]["cash"]
    if proceeds is None:
        raise ValueError("Insufficient bids for a complete sale")
    bid, ask = prices["bid"], prices["ask"]
    return {
        "market_id": current["id"],
        "proceeds": proceeds,
        "pnl": proceeds - paid,
        "midpoint": (bid + ask) / 2 if ask is not None else None,
        "book_ms": source,
    }
