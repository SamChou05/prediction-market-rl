"""Read public binary markets and anonymous depth for the paper desk."""

import json
import math
import re
import time
from decimal import Decimal
from urllib.parse import urlsplit

import httpx

from pmrl.public import BOOK, MARKETS, _strings, _valid_token

_GAMMA = "https://gamma-api.polymarket.com"
_SLUG = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,255}")
_ID = re.compile(r"[1-9][0-9]{0,23}")
_CONDITION = re.compile(r"0x[0-9a-fA-F]{64}")
_MAX_BYTES = 16 * 1024**2


def _get(client: httpx.Client, url: str, params: dict | None = None, *, parse_float=float):
    target = urlsplit(url)
    if target.scheme != "https" or target.netloc not in {
        "gamma-api.polymarket.com",
        "clob.polymarket.com",
    }:
        raise ValueError("Expected a fixed public Polymarket API host")
    # A fresh request leaves out client-level headers, cookies and query params.
    request = httpx.Request("GET", url, params=params, headers={"Accept": "application/json"})
    response = client.send(request, auth=None, follow_redirects=False, stream=True)
    try:
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > _MAX_BYTES:
                raise ValueError("Public response too large. Try a narrower search.")
            body.extend(chunk)
        received_ms = time.time_ns() // 1_000_000
        try:
            return json.loads(body, parse_float=parse_float), received_ms
        except ValueError as exc:
            raise ValueError("Expected JSON from the public market feed") from exc
    finally:
        response.close()


def _number(value, field: str, *, allow_zero: bool = False) -> float:
    if type(value) not in (str, int, float):
        raise ValueError(f"Expected a number for {field}")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid number for {field}") from exc
    if not math.isfinite(result) or result < 0 or (not allow_zero and result == 0):
        raise ValueError(f"Invalid value for {field}")
    return result


def _fee(row: dict) -> float | None:
    if row.get("feesEnabled") is False:
        return 0.0
    schedule = row.get("feeSchedule")
    if not isinstance(schedule, dict) or schedule.get("takerOnly") is not True:
        return None
    try:
        exponent = _number(schedule.get("exponent"), "fee exponent")
        rate = _number(schedule.get("rate"), "fee rate", allow_zero=True)
    except ValueError:
        return None
    return rate if exponent == 1 and rate <= 1 else None


def _slug(value) -> bool:
    return isinstance(value, str) and _SLUG.fullmatch(value) is not None


def _market(row: dict, parent: str = "") -> dict:
    if (
        not isinstance(row, dict)
        or row.get("active") is not True
        or row.get("closed") is not False
        or row.get("archived") is True
        or row.get("enableOrderBook") is not True
        or row.get("acceptingOrders") is not True
    ):
        raise ValueError("This market is inactive or unavailable for quoting")
    try:
        outcomes = [label.strip() for label in _strings(row.get("outcomes"))]
        tokens = _strings(row.get("clobTokenIds"))
    except ValueError as exc:
        raise ValueError("Missing or malformed outcome and token lists") from exc
    if (
        len(outcomes) != 2
        or not all(outcomes)
        or outcomes[0].casefold() == outcomes[1].casefold()
        or len(tokens) != 2
        or not all(map(_valid_token, tokens))
        or int(tokens[0]) == int(tokens[1])
    ):
        raise ValueError("Expected two distinct outcomes and corresponding public tokens")

    market_id = str(row.get("id", ""))
    slug, question = row.get("slug"), row.get("question")
    condition, end = row.get("conditionId"), row.get("endDate") or ""
    if (
        not _ID.fullmatch(market_id)
        or not _slug(slug)
        or not isinstance(condition, str)
        or not _CONDITION.fullmatch(condition)
        or not isinstance(question, str)
        or not question.strip()
        or not isinstance(end, str)
    ):
        raise ValueError("Invalid public market identity or description")

    if not parent and isinstance(row.get("events"), list):
        parent = next(
            (e["slug"] for e in row["events"] if isinstance(e, dict) and _slug(e.get("slug"))), ""
        )
    volume = row.get("volume24hr")
    rules = row.get("description")
    return {
        "id": market_id,
        "question": question.strip(),
        "rules": rules.strip() if isinstance(rules, str) else "",
        "slug": slug,
        "url": f"https://polymarket.com/event/{parent}" if _slug(parent) else "",
        "condition_id": condition,
        "outcomes": outcomes,
        "tokens": tokens,
        "volume": _number(0 if volume is None else volume, "24h volume", allow_zero=True),
        "fee_rate": _fee(row),
        "min_size": _number(row.get("orderMinSize"), "minimum order size"),
        "end_date": end,
    }


def _event_rows(event: dict, slug: str | None = None, child: str | None = None):
    if not isinstance(event, dict) or not isinstance(event.get("markets"), list):
        raise ValueError("Expected an event with a list of markets")
    parent = event.get("slug")
    if slug and slug != parent:
        raise ValueError("The public event did not match the requested slug")
    if event.get("closed") is True or event.get("active") is False:
        return
    for row in event["markets"]:
        if isinstance(row, dict) and (not child or row.get("slug") == child):
            yield row, parent


def _event_query(query: str) -> tuple[str, str | None]:
    parsed = urlsplit(query)
    path = parsed.path.removesuffix("/").split("/")
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() not in ("polymarket.com", "www.polymarket.com")
        or len(path) not in (3, 4)
        or path[:2] != ["", "event"]
        or not all(map(_slug, path[2:]))
    ):
        raise ValueError("Use an official https://polymarket.com/event/... URL")
    return path[2], path[3] if len(path) == 4 else None


def discover_markets(client: httpx.Client, limit: int = 12, query: str = "") -> list[dict]:
    """Find active two-outcome markets, preserving each pair's original token order."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 to 100")
    if not isinstance(query, str) or len(query) > 1024:
        raise ValueError("Expected a short market name, ID, slug or event URL")
    query = query.strip()
    exact = False
    if not query:
        rows, _ = _get(
            client,
            MARKETS,
            {
                "active": "true",
                "closed": "false",
                "order": "volume24hr",
                "ascending": "false",
                "limit": min(100, max(24, 2 * limit)),
            },
        )
        if not isinstance(rows, list):
            raise ValueError("Expected a list of public markets")
        candidates = ((row, "") for row in rows)
    elif query.isdecimal():
        if not _ID.fullmatch(query):
            raise ValueError("Expected a positive decimal market ID")
        row, _ = _get(client, f"{MARKETS}/{query}")
        market = _market(row)
        if market["id"] != query:
            raise ValueError("The public market did not match the requested ID")
        return [market]
    elif "://" in query or query.startswith("/") or urlsplit(query).scheme:
        slug, child = _event_query(query)
        event, _ = _get(client, f"{_GAMMA}/events/slug/{slug}")
        candidates = _event_rows(event, slug, child)
        exact = True
    elif _slug(query) and ("-" in query or "_" in query):
        try:
            row, _ = _get(client, f"{MARKETS}/slug/{query}")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            event, _ = _get(client, f"{_GAMMA}/events/slug/{query}")
            candidates = _event_rows(event, query)
            exact = True
        else:
            market = _market(row)
            if market["slug"] != query:
                raise ValueError("The public market did not match the requested slug")
            return [market]
    else:
        data, _ = _get(
            client,
            f"{_GAMMA}/public-search",
            {
                "q": query,
                "events_status": "active",
                "limit_per_type": min(limit, 20),
                "search_profiles": "false",
                "search_tags": "false",
                "keep_closed_markets": 0,
            },
        )
        if not isinstance(data, dict) or not isinstance(data.get("events", []), list):
            raise ValueError("Expected a public search response")
        candidates = (
            pair
            for event in data.get("events", [])
            if isinstance(event, dict) and isinstance(event.get("markets"), list)
            for pair in _event_rows(event)
        )

    markets = {}
    for row, parent in candidates:
        try:
            market = _market(row, parent)
        except ValueError:
            continue
        markets.setdefault(market["id"], market)
    if exact and not markets:
        raise ValueError("No active binary market matched this event")
    return sorted(markets.values(), key=lambda m: m["volume"], reverse=True)[:limit]


def _depth(rows, tick: float, *, bids: bool) -> list[list[float]]:
    if not isinstance(rows, list):
        raise ValueError("Expected a list of price levels on each side")
    total = {}
    increment = Decimal(str(tick))
    for level in rows:
        if not isinstance(level, dict):
            raise ValueError("Expected an order book level")
        price = _number(level.get("price"), "level price")
        size = _number(level.get("size"), "level size")
        if price >= 1 or Decimal(str(price)) % increment:
            raise ValueError("Price must be inside (0, 1) and on the current tick grid")
        total[price] = total.get(price, 0) + Decimal(str(size))
    return [[p, _number(float(total[p]), "total size")] for p in sorted(total, reverse=bids)]


def fetch_book(client: httpx.Client, market: dict, index: int) -> dict:
    """Fetch every public depth level for one outcome, sorted best price first."""
    if type(index) is not int or index not in (0, 1):
        raise ValueError("Outcome index must be 0 or 1")
    if not isinstance(market, dict) or not isinstance(market.get("tokens"), list):
        raise ValueError("Expected a market from discover_markets")
    tokens, condition = market["tokens"], market.get("condition_id")
    if (
        len(tokens) != 2
        or not all(map(_valid_token, tokens))
        or int(tokens[0]) == int(tokens[1])
        or not isinstance(condition, str)
        or not _CONDITION.fullmatch(condition)
    ):
        raise ValueError("Invalid public market token pair or condition ID")
    token = tokens[index]
    data, received = _get(client, BOOK, {"token_id": token})
    if not isinstance(data, dict) or data.get("asset_id") != token:
        raise ValueError("Order book token does not match the selected outcome")
    if not isinstance(data.get("market"), str) or data["market"].lower() != condition.lower():
        raise ValueError("Order book condition does not match the selected market")
    source = str(data.get("timestamp"))
    if not re.fullmatch(r"[1-9][0-9]{12}", source):
        raise ValueError("Expected the book timestamp in Unix milliseconds")
    tick = _number(data.get("tick_size"), "tick size")
    if not 1e-12 <= tick <= 0.5:
        raise ValueError("Invalid tick size")
    bids = _depth(data.get("bids"), tick, bids=True)
    asks = _depth(data.get("asks"), tick, bids=False)
    if bids and asks and bids[0][0] >= asks[0][0]:
        raise ValueError("The public order book is locked or crossed")
    return {
        "bids": bids,
        "asks": asks,
        "token_id": token,
        "source_ms": int(source),
        "received_ms": received,
        "tick": tick,
        "min_size": _number(data.get("min_order_size"), "minimum order size"),
    }
