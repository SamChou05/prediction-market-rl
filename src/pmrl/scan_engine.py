"""A prospective five-minute directional strategy. Public reads and simulated fills only."""

import time

import httpx

from pmrl.desk_cost import quote
from pmrl.desk_feed import fetch_book
from pmrl.scan_feed import current_market
from pmrl.scan_signal import reference

VERSION = "twap-proxy-v1"
SYMBOLS = ("BTC", "ETH", "SOL", "XRP")
SHARES = 10
BUFFER = 0.005
MIN_EDGE = 0.03
MAX_SPREAD = 0.05
DELAY = 1.0
FIRST = 120
LAST = 210
BANKROLL = 1000.0
MAX_OPEN = 100.0


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def _eligible(start: int, now: int) -> bool:
    return (start + FIRST) * 1000 <= now < (start + LAST) * 1000


def _fresh(book, now):
    return (
        0 <= now - book["received_ms"] <= 5_000
        and book["source_ms"] <= book["received_ms"] + 500
        and now - book["source_ms"] <= 5_000
    )


def _price(market, book, index, prob):
    if book["token_id"] != market["tokens"][index]:
        raise ValueError("Outcome token mismatch")
    minimum = max(book["min_size"], market["min_size"])
    q = quote({**book, "min_size": minimum}, SHARES, market["fee_rate"], prob)
    if q["spread"] is None or q["spread"] > MAX_SPREAD:
        raise ValueError("One-sided or wide spread")
    buy = q["buy"]
    if buy["cash"] is None:
        raise ValueError("Missing fees, insufficient depth or below minimum")
    # Apply a conservative $1 notional floor before fees.
    if buy["vwap"] * SHARES < 1:
        raise ValueError("Entry below $1 before fees")
    cost = buy["cash"] + SHARES * BUFFER
    return {
        "index": index,
        "side": market["outcomes"][index],
        "probability": prob,
        "midpoint": (q["bid"] + q["ask"]) / 2,
        "bid": q["bid"],
        "ask": q["ask"],
        "vwap": buy["vwap"],
        "levels": buy["levels"],
        "worst": buy["worst"],
        "fee": buy["fee"],
        "buffer": SHARES * BUFFER,
        "cost": cost,
        "edge": prob - cost / SHARES,
        "source_ms": book["source_ms"],
        "received_ms": book["received_ms"],
    }


def _snapshot(book):
    # Retain enough original levels to reproduce the depth walk, including rejected fills.
    rows, total = [], 0
    for row in book["asks"]:
        rows.append(row)
        total += row[1]
        if total >= SHARES:
            break
    return {**book, "bids": book["bids"][:1], "asks": rows}


def _check_times(start, ref, now):
    if not _eligible(start, now):
        raise ValueError("Outside the decision window")
    if not (
        0 <= now - ref["received_ms"] <= 10_000
        and ref["source_ms"] <= ref["received_ms"] + 500
        and now - ref["source_ms"] <= 10_000
    ):
        raise ValueError("Reference quote too old or clocks disagree")


def observe(client: httpx.Client, symbol: str, start: int) -> dict:
    """Commit to one outcome before looking at a delayed, independently fetched book."""
    row = {
        "symbol": symbol,
        "start": start,
        "began_ms": now_ms(),
        "shares": SHARES,
        "status": "skip",
        "version": VERSION,
        "reason": "",
        "books": [],
    }
    try:
        if not _eligible(start, now_ms()):
            raise ValueError("Outside the decision window")
        market = current_market(client, symbol, start)
        row["market"] = market
        ref = reference(client, symbol, start)
        row["reference"] = ref
        if not 0 <= ref["up"] <= 1:
            raise ValueError("Invalid forecast")
        candidates = []
        problems = []
        for index, probability in enumerate((ref["up"], 1 - ref["up"])):
            book = fetch_book(client, market, index)
            row["books"].append(_snapshot(book))
            try:
                candidates.append(_price(market, book, index, probability))
            except ValueError as exc:
                problems.append(str(exc))
        decision = now_ms()
        row["decision_ms"] = decision
        _check_times(start, ref, decision)
        if not all(_fresh(b, decision) for b in row["books"]):
            raise ValueError("Stale book or clock mismatch")
        if abs(row["books"][0]["source_ms"] - row["books"][1]["source_ms"]) > 2_000:
            raise ValueError("Book timestamps too far apart")
        if not candidates:
            raise ValueError(" / ".join(dict.fromkeys(problems)))
        chosen = max(candidates, key=lambda c: c["edge"])
        row["signal"] = chosen
        if chosen["edge"] < MIN_EDGE:
            raise ValueError("Below edge threshold")
        # Treat the signal as a limit on all-in cost. No switching sides at confirmation.
        time.sleep(DELAY)
        index = chosen["index"]
        book = fetch_book(client, market, index)
        row["confirmation"] = _snapshot(book)
        now = now_ms()
        _check_times(start, ref, now)
        if (
            not _fresh(book, now)
            or book["received_ms"] - decision < DELAY * 1000
            or book["source_ms"] <= max(decision, chosen["source_ms"])
        ):
            raise ValueError("No fresh confirmation after delay")
        fill = _price(market, book, index, chosen["probability"])
        row["recheck"] = fill
        if fill["edge"] < MIN_EDGE:
            raise ValueError("Edge vanished on recheck")
        row["status"] = "trade"
    except httpx.HTTPError:
        row["reason"] = "Public feed unavailable"
    except (KeyError, IndexError, TypeError, ArithmeticError):
        row["reason"] = "Invalid public data"
    except ValueError as exc:
        row["reason"] = str(exc)[:180]
    row["finished_ms"] = now_ms()
    return row
