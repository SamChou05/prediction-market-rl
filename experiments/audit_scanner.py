"""Independently reprice stored paper buys using Decimal, with no public requests."""

import argparse
import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from math import isclose, log
from pathlib import Path
from statistics import NormalDist

D = Decimal


def _check(test, message):
    if not test:
        raise ValueError(message)


def _near(stored, recomputed, name):
    _check(isclose(stored, recomputed, abs_tol=1e-10, rel_tol=1e-10), f"Mismatch in {name}")


def _walk(row, book, detail, probability):
    count = row["shares"]
    market = row["market"]
    rate = market["fee_rate"]
    _check(book["token_id"] == market["tokens"][row["signal"]["index"]], "Wrong token")
    _check(count >= max(market["min_size"], book["min_size"]), "Size below minimum")
    _check(0 < book["asks"][0][0] - book["bids"][0][0] <= D("0.05"), "Invalid spread")
    remaining = count
    gross = fees = D(0)
    for price, quantity in book["asks"]:
        size = min(remaining, quantity)
        gross += size * price
        fees += size * price * (1 - price) * rate
        remaining -= size
    _check(remaining == 0 and gross >= 1, "Insufficient liquidity or notional")
    allowance = D("0.005") * count
    cost = gross + fees + allowance
    edge = probability - float(cost / count)
    for key, expected in [
        ("fee", fees),
        ("buffer", allowance),
        ("vwap", gross / count),
        ("cost", cost),
        ("probability", probability),
        ("edge", edge),
    ]:
        _near(detail[key], expected, key)
    _check(edge >= 0.03 - 1e-10, "Below 3-cent threshold")
    return gross, fees, allowance


def audit_entry(row, stored):
    """Repeat the model calculation from retained inputs and both price walks."""
    decision = row["decision_ms"]
    offset = decision - row["start"] * 1000
    _check(120_000 <= offset < 210_000, "Decision outside sampling window")
    _check(row["shares"] == 10, "Unexpected quantity")
    ref = row["reference"]
    _check(ref["source_ms"] <= ref["received_ms"] <= decision, "Post-decision reference")
    minutes = ((row["start"] + 300) * 1000 - ref["source_ms"] - 40_000) / 60_000
    sigma = max(0.0002, float(ref["raw_sigma"]))
    sd = (minutes * sigma**2 + 0.0002**2) ** 0.5
    up = NormalDist().cdf(log(float(ref["spot"] / ref["anchor"])) / sd)
    _near(ref["up"], up, "reference probability")
    index = row["signal"]["index"]
    probability = up if index == 0 else 1 - up
    first = row["books"][index]
    second = row["confirmation"]
    _check(first["received_ms"] <= decision, "Initial book after decision")
    _check(
        second["received_ms"] >= decision + 1000
        and second["source_ms"] > max(decision, first["source_ms"]),
        "Stale confirmation",
    )
    _walk(row, first, row["signal"], probability)
    totals = _walk(row, second, row["recheck"], probability)
    _near(stored, sum(totals), "ledger cost")
    return totals


def audit(path: Path):
    observed = settled = pending = 0
    gross = fees = penalty = exposure = D(0)
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for symbol, start, detail, stored, result in db.execute(
            "SELECT symbol,start,detail,cost,result FROM observations ORDER BY start,symbol"
        ):
            row = json.loads(detail, parse_float=Decimal)
            observed += 1
            _check(
                row["version"] == "twap-proxy-v1"
                and row["symbol"] == symbol
                and row["start"] == start,
                "Wrong ledger identity",
            )
            if row["status"] == "skip":
                _check(stored is None and result is None, "A skipped trade was charged")
                continue
            _check(row["status"] == "trade" and stored is not None, "Missing trade cost")
            paid, fee, extra = audit_entry(row, stored)
            if result is None:
                pending += 1
                exposure += paid + fee + extra
                continue
            _check(result in (0, 1), "Invalid result")
            settled += 1
            gross += row["shares"] * result - paid
            fees += fee
            penalty += extra
    net = gross - fees - penalty
    return {
        "decisions": observed,
        "verified_entries": settled + pending,
        "open": pending,
        "open_cost": float(exposure),
        "settled": settled,
        "gross_pnl": float(gross) if settled else None,
        "fees": float(fees),
        "allowance": float(penalty),
        "net_pnl": float(net) if settled else None,
        "net_with_double_allowance": float(net - penalty) if settled else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=Path("runs/desk/forecasts.scanner.sqlite3"))
    print(json.dumps(audit(parser.parse_args().ledger), indent=2))
