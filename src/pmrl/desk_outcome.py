"""Check a saved paper forecast against both public Polymarket market records."""

import json
from decimal import Decimal, InvalidOperation

import httpx

from pmrl.desk_feed import _CONDITION, _ID, _get, _slug
from pmrl.public import MARKETS, _strings, _valid_token

_CLOB = "https://clob.polymarket.com/markets"


def _record(client: httpx.Client, url: str) -> dict:
    try:
        data, _ = _get(client, url, parse_float=Decimal)
    except (InvalidOperation, RecursionError) as exc:
        raise ValueError("Malformed public market record") from exc
    if not isinstance(data, dict) or type(data.get("closed")) is not bool:
        raise ValueError("Invalid public market record")
    return data


def _payout(price) -> int:
    # Never round a nearly settled price to 0 or 1, or treat a boolean as a price.
    if price in ("0", "1") or (type(price) in (int, Decimal) and price in (0, 1)):
        return int(price)
    raise ValueError("Expected an exact binary payout")


def _identity(market: dict, index: int) -> None:
    if not isinstance(market, dict) or type(index) is not int or index not in (0, 1):
        raise ValueError("Expected a binary market and an outcome index of 0 or 1")
    market_id, condition = market.get("id"), market.get("condition_id")
    if (
        not isinstance(market_id, str)
        or not _ID.fullmatch(market_id)
        or not isinstance(condition, str)
        or not _CONDITION.fullmatch(condition)
        or not _slug(market.get("slug"))
    ):
        raise ValueError("Invalid market ID, condition ID or slug")
    labels, ids = market.get("outcomes"), market.get("tokens")
    if (
        not isinstance(labels, list)
        or len(labels) != 2
        or not all(isinstance(s, str) and s.strip() for s in labels)
        or labels[0].casefold() == labels[1].casefold()
        or not isinstance(ids, list)
        or len(ids) != 2
        or not all(map(_valid_token, ids))
        or int(ids[0]) == int(ids[1])
    ):
        raise ValueError("Expected two distinct outcomes and corresponding token IDs")


def check_outcome(client: httpx.Client, market: dict, index: int) -> int | None:
    """Return the selected token's payout, or None while awaiting resolution.

    Mismatched identities and unsupported settlements raise ValueError. Transport
    failures propagate separately so callers can retry without scoring a forecast.
    """
    _identity(market, index)
    condition, slug = market["condition_id"], market["slug"]
    labels, ids = market["outcomes"], market["tokens"]
    gamma = _record(client, f"{MARKETS}/{market['id']}")
    if (
        str(gamma.get("id")) != market["id"]
        or gamma.get("conditionId") != condition
        or gamma.get("slug") != slug
        or [s.strip() for s in _strings(gamma.get("outcomes"))] != labels
        or _strings(gamma.get("clobTokenIds")) != ids
    ):
        raise ValueError("Gamma market does not match the saved forecast")
    statuses = [gamma.get(k) for k in ("resolutionStatus", "umaResolutionStatus")]
    if not gamma["closed"] or "resolved" not in statuses:
        return None
    if any(s not in (None, "", "resolved") for s in statuses):
        raise ValueError("Conflicting Gamma resolution statuses")

    prices = gamma.get("outcomePrices")
    if isinstance(prices, str):
        try:
            prices = json.loads(prices, parse_float=Decimal)
        except (InvalidOperation, RecursionError) as exc:
            raise ValueError("Malformed settlement prices") from exc
    if not isinstance(prices, list) or len(prices) != 2:
        raise ValueError("Expected two settlement prices")
    payouts = [_payout(p) for p in prices]
    if sum(payouts) != 1:
        raise ValueError("Expected exactly one winner")

    clob = _record(client, f"{_CLOB}/{condition}")
    if clob.get("market_slug") != slug or clob.get("condition_id") != condition:
        raise ValueError("CLOB market does not match the saved forecast")
    if not clob["closed"]:
        return None
    tokens = clob.get("tokens")
    if (
        not isinstance(tokens, list)
        or len(tokens) != 2
        or not all(isinstance(t, dict) for t in tokens)
    ):
        raise ValueError("Expected two CLOB tokens")
    for token_id, name, payout in zip(ids, labels, payouts, strict=True):
        token = next((t for t in tokens if t.get("token_id") == token_id), None)
        if (
            token is None
            or not isinstance(token.get("outcome"), str)
            or token["outcome"].strip() != name
            or token.get("winner") is not bool(payout)
            or _payout(token.get("price")) != payout
        ):
            raise ValueError("CLOB tokens or payout disagree with the saved forecast and Gamma")
    return payouts[index]
