"""Read-only taker estimates for a single binary outcome's displayed depth."""

from fractions import Fraction
from math import ceil
from sys import float_info

type Level = tuple[Fraction, Fraction]


def _number(value: object, name: str) -> Fraction:
    if type(value) not in (int, float) or not 0 <= value <= float_info.max:
        raise ValueError(f"{name} must be a finite nonnegative number")
    # Keep the supplied decimal quantities exact until the JSON boundary, including
    # the decision about whether fractional sizes cover the entire request.
    return Fraction(str(value))


def _unit(value: object, name: str) -> Fraction | None:
    if value is None:
        return None
    number = _number(value, name)
    if number > 1:
        raise ValueError(f"{name} must be between zero and one")
    return number


def _levels(rows: list, tick: Fraction, *, bids: bool) -> list[Level]:
    if not isinstance(rows, list):
        raise ValueError("book sides must be lists")
    result = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("expected [price, size] levels")
        price, size = _number(row[0], "price"), _number(row[1], "size")
        if not 0 < price < 1 or price % tick:
            raise ValueError("price must be inside (0, 1) and on the tick grid")
        if not size:
            raise ValueError("level size must be positive")
        if result:
            prior = result[-1][0]
            if (bids and price >= prior) or (not bids and price <= prior):
                raise ValueError("price levels must be distinct and sorted best first")
        result.append((price, size))
    return result


def _book(book: dict) -> tuple[Fraction, list[Level], list[Level]]:
    if not isinstance(book, dict):
        raise ValueError("expected a book object")
    minimum = _number(book.get("min_size"), "min_size")
    tick = _number(book.get("tick"), "tick")
    if not minimum or not 0 < tick < 1:
        raise ValueError("expected positive min_size and tick inside (0, 1)")
    bids = _levels(book.get("bids", []), tick, bids=True)
    asks = _levels(book.get("asks", []), tick, bids=False)
    if bids and asks and bids[0][0] >= asks[0][0]:
        raise ValueError("locked or crossed book")
    return minimum, bids, asks


def _walk(levels: list[Level], shares: int, rate: Fraction | None, *, buy: bool) -> dict:
    filled = gross = fees = Fraction(0)
    worst = None
    used = 0
    for price, size in levels:
        take = min(size, shares - filled)
        gross += take * price
        if rate is not None:
            fees += take * rate * price * (1 - price)
        filled += take
        used += 1
        worst = price
        if filled == shares:
            break
    vwap = gross / filled if filled else None
    complete = filled == shares
    cash = None
    if complete and rate is not None:
        cash = gross + fees if buy else gross - fees
    return {
        "filled": filled,
        "complete": complete,
        "vwap": vwap,
        "worst": worst,
        "fee": fees if filled and rate is not None else None,
        "cash": cash,
        "impact": abs(vwap - levels[0][0]) if filled else None,
        "levels": used,
    }


def _numbers(data: dict) -> dict:
    return {k: float(v) if isinstance(v, Fraction) else v for k, v in data.items()}


def size_ladder(book: dict, fee_rate: float | None) -> list[dict]:
    """Compare independent entry sizes on the same validated snapshot."""
    minimum, _, asks = _book(book)
    rate = _unit(fee_rate, "fee_rate")
    first = ceil(minimum)
    rows = []
    for shares in sorted({first, 100, 1_000, 10_000}):
        if not first <= shares <= 1_000_000:
            continue
        buy = _walk(asks, shares, rate, buy=True)
        cost = buy["cash"]
        rows.append(
            _numbers(
                {
                    "shares": shares,
                    "cost": cost,
                    "breakeven": cost / shares if cost is not None else None,
                    "filled": buy["filled"],
                }
            )
        )
    return rows


def quote(
    book: dict, shares: int, fee_rate: float | None, probability: float | None = None
) -> dict:
    """Walk asks to buy and bids to sell the same number of shares independently.

    Cash is a positive cost or receipt in dollars. Impact measures adverse price
    movement per share from the best level, before fees. A partial walk describes
    only visible shares. Cash requires full depth, a legal size and a known rate.
    Fees estimate each level separately, without rebates or venue rounding. EV
    assumes a $1 payout on success and holding to settlement, with no exit sale.
    """
    if type(shares) is not int or not 1 <= shares <= 1_000_000:
        raise ValueError("shares must be an integer from 1 to 1000000")
    minimum, bids, asks = _book(book)
    rate = _unit(fee_rate, "fee_rate")
    chance = _unit(probability, "probability")
    bid = bids[0][0] if bids else None
    ask = asks[0][0] if asks else None
    spread = ask - bid if bids and asks else None

    buy = _walk(asks if shares >= minimum else [], shares, rate, buy=True)
    sell = _walk(bids if shares >= minimum else [], shares, rate, buy=False)
    paid, received = buy["cash"], sell["cash"]
    return _numbers(
        {
            "shares": shares,
            "bid": bid,
            "ask": ask,
            "spread": spread,
            "minimum": minimum,
            "buy": _numbers(buy),
            "sell": _numbers(sell),
            "breakeven": paid / shares if paid is not None else None,
            "roundtrip_loss": paid - received if None not in (paid, received) else None,
            "expected_pnl": chance * shares - paid if None not in (chance, paid) else None,
            "probability": chance,
            "fee_rate": rate,
        }
    )
