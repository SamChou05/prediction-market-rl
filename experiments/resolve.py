"""Check a BTC Up/Down resolution independently from the offline paper policy."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import httpx

from pmrl.public import MARKETS

CLOB = "https://clob.polymarket.com/markets"


def _epoch(value: str) -> float:
    dt = datetime.fromisoformat(value)
    if dt.utcoffset() is None:
        raise ValueError("expected a timezone")
    return dt.timestamp()


def verify(gamma: dict, clob: dict, start: int, token_id: str) -> dict:
    """Cross-check the two public views. Require a unique winner and exact binary payout."""
    slug = f"btc-updown-5m-{start}"
    if (
        start % 300
        or gamma["slug"] != slug
        or clob["market_slug"] != slug
        or gamma["conditionId"] != clob["condition_id"]
        or _epoch(gamma["eventStartTime"]) != start
        or _epoch(gamma["endDate"]) != start + 300
    ):
        raise ValueError("market identity or session mismatch")
    if (
        gamma["closed"] is not True
        or clob["closed"] is not True
        or gamma.get("resolutionStatus", gamma.get("umaResolutionStatus")) != "resolved"
    ):
        raise ValueError("not yet resolved")
    names = json.loads(gamma["outcomes"])
    ids = json.loads(gamma["clobTokenIds"])
    prices = json.loads(gamma["outcomePrices"])
    if (
        names != ["Up", "Down"]
        or len(ids) != 2
        or len(set(ids)) != 2
        or ids[0] != token_id
        or sorted(prices) != ["0", "1"]
        or len(clob["tokens"]) != 2
    ):
        raise ValueError("require a verified binary Up/Down market")
    for i, name in enumerate(names):
        tokens = [t for t in clob["tokens"] if t["token_id"] == ids[i] and t["outcome"] == name]
        if (
            len(tokens) != 1
            or tokens[0]["winner"] is not bool(int(prices[i]))
            or tokens[0]["price"] != int(prices[i])
        ):
            raise ValueError("settlement sources disagree")
    return {"start": start, "token_id": token_id, "settlement": int(prices[0])}


def resolve(client: httpx.Client, start: int, token_id: str) -> dict:
    market = client.get(f"{MARKETS}/slug/btc-updown-5m-{start}")
    market.raise_for_status()
    gamma = market.json()
    condition = gamma["conditionId"]
    if not re.fullmatch("0x[0-9a-fA-F]{64}", condition):
        raise ValueError("invalid condition ID")
    clob = client.get(f"{CLOB}/{condition}")
    clob.raise_for_status()
    return verify(gamma, clob.json(), start, token_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        with httpx.Client(timeout=10) as client:
            result = resolve(client, args.start, args.token)
        with args.out.open("x", encoding="utf-8") as f:
            f.write(json.dumps(result, indent=2) + "\n")
    except (ValueError, TypeError, KeyError, httpx.HTTPError, OSError) as exc:
        parser.error(f"no outcome saved: {exc}")


if __name__ == "__main__":
    main()
