"""Inspect one captured top-of-book tape and compare paper fills under timing assumptions."""

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from itertools import pairwise, product
from pathlib import Path
from statistics import fmean

import numpy as np

from pmrl.agents import baseline, load
from pmrl.replay import Record, read_books, replay
from pmrl.spec import BookSnapshot, MarketConfig, Policy

LATENCIES = (0, 250, 1000)
MAX_AGES = (5000, 60_000)
MAX_GAP = 8000


def _distribution(values: list[int]) -> Record | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, [50, 95], method="linear")
    return {"p50": float(p50), "p95": float(p95), "max": max(values)}


def _quality(books: list[BookSnapshot], max_gap_ms: int) -> Record:
    # Fingerprint exactly the observations used, even when more rows arrive later.
    digest = hashlib.sha256()
    ages, sources = [], set()
    watermark = -1
    regressions = 0
    for book in books:
        data = json.dumps(asdict(book), sort_keys=True, separators=(",", ":"))
        digest.update((data + "\n").encode())
        if book.source_ms is not None:
            ages.append(book.timestamp_ms - book.source_ms)
            sources.add(book.source_ms)
            regressions += book.source_ms < watermark
            watermark = max(watermark, book.source_ms)

    intervals = []
    price_changes = depth_only = tick_changes = gaps = 0
    for old, new in pairwise(books):
        intervals.append(new.timestamp_ms - old.timestamp_ms)
        gaps += new.gap_before or intervals[-1] > max_gap_ms
        if (old.bid, old.ask) != (new.bid, new.ask):
            price_changes += 1
        elif (old.bid_size, old.ask_size) != (new.bid_size, new.ask_size):
            depth_only += 1
        tick_changes += old.tick_size != new.tick_size
    return {
        "observations_sha256": digest.hexdigest(),
        "token_id": books[0].token_id,
        "snapshots": len(books),
        "first_ms": books[0].timestamp_ms,
        "last_ms": books[-1].timestamp_ms,
        "interval_ms": _distribution(intervals),
        "gaps": gaps,
        "source_age_ms": _distribution(ages),
        "unknown_source": len(books) - len(ages),
        "distinct_source_ms": len(sources),
        "source_regressions": regressions,
        "price_changes": price_changes,
        "depth_only_changes": depth_only,
        "tick_changes": tick_changes,
    }


def _eligible_touch(
    old: Record, book: BookSnapshot, size: int, latency_ms: int
) -> tuple[int, float] | None:
    """Apply timing and size filters to a touch already identified by the engine."""
    update = book.source_ms if book.source_ms is not None else book.timestamp_ms
    if update <= old["timestamp_ms"] + latency_ms:
        return None
    bid, ask = old["quote_bid"], old["quote_ask"]
    if bid is not None and abs(book.ask - bid) < book.tick_size / 2 and book.ask_size >= size:
        return 1, bid
    if ask is not None and abs(book.bid - ask) < book.tick_size / 2 and book.bid_size >= size:
        return -1, ask
    return None


def _markouts(books: list[BookSnapshot], trace: list[Record], size: int, latency_ms: int) -> Record:
    # This second pass runs only after replay, so no future price can reach the policy.
    observations = {"through": [], "touch": []}
    following = {"through": [], "touch": []}
    for i, row in enumerate(trace):
        if row["status"] == "fill":
            kind = "through"
            side = 1 if row["fill_quantity"] > 0 else -1
            price = row["fill_price"]
        elif row["status"] == "touch":
            kind = "touch"
            candidate = _eligible_touch(trace[i - 1], books[i], size, latency_ms)
            if candidate is None:
                continue
            side, price = candidate
        else:
            continue
        observations[kind].append(side * (row["mark"] - price))
        if i + 1 < len(trace):
            future = trace[i + 1]
            if future["status"] not in {"stale", "gap", "tick_change"}:
                following[kind].append(side * (future["mark"] - price))
    return {
        kind: {
            "n": len(values),
            "mean_now": fmean(values) if values else None,
            "n_next": len(following[kind]),
            "mean_next": fmean(following[kind]) if following[kind] else None,
        }
        for kind, values in observations.items()
    }


def _scenario(
    books: list[BookSnapshot],
    policies: dict[str, Policy],
    config: MarketConfig,
    latency_ms: int,
    max_age_ms: int,
    max_gap_ms: int,
) -> Record:
    settings = {"latency_ms": latency_ms, "max_age_ms": max_age_ms}
    case = {**settings, "policies": {}}
    for name, policy in policies.items():
        trace = []
        result = replay(
            books, policy, config, **settings, max_gap_ms=max_gap_ms, on_step=trace.append
        )
        if name == "fixed":
            # Every policy sees the same freshness and mark sequence.
            for key in (
                "status",
                "decisions",
                "decisions_past_horizon",
                "stale",
                "mark",
                "mark_timestamp_ms",
            ):
                case[key] = result[key]
        metrics = {
            key: result[key]
            for key in (
                "quotes",
                "fills",
                "buy_fills",
                "sell_fills",
                "touches",
                "pre_quote_crosses",
                "latency_crosses",
                "insufficient_size",
                "inventory",
                "max_abs_inventory",
                "fees",
            )
        }
        # Payout is for the recorded token, which may be the NO leg.
        metrics.update(
            marked_pnl=result["pnl"] if result["mark"] is not None else None,
            pnl_if_zero=result["cash"],
            pnl_if_one=result["cash"] + result["inventory"],
            markouts=_markouts(books, trace, config.order_size, latency_ms),
        )
        case["policies"][name] = metrics
    return case


def analyze(
    tape: Path,
    *,
    model: Path | None = None,
    latency_ms: Sequence[int] = LATENCIES,
    max_age_ms: Sequence[int] = MAX_AGES,
    max_gap_ms: int = MAX_GAP,
    steps: int | None = None,
) -> Record:
    """Validate once and compare the same captured prefix across all scenarios."""
    if not latency_ms or not max_age_ms:
        raise ValueError("latency_ms and max_age_ms each need at least one value")
    books = list(read_books(tape))
    if not books:
        raise ValueError("empty tape")
    policies = {name: baseline(name) for name in ("fixed", "inventory")}
    config = MarketConfig()
    checkpoint = None
    if model is not None:
        learned = load(model)
        meta = learned.metadata
        policies[meta["algorithm"]] = learned
        config = MarketConfig(**meta["config"])
        checkpoint = {
            "algorithm": meta["algorithm"],
            "seed": meta["seed"],
            "training_steps": meta["actual_steps"],
            "training_horizon": config.steps,
            "sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest(),
        }
    if steps is not None:
        config = replace(config, steps=steps)
    grid = product(dict.fromkeys(latency_ms), dict.fromkeys(max_age_ms))
    return {
        "schema_version": 1,
        "tape": _quality(books, max_gap_ms),
        "model": checkpoint,
        "settings": {
            "steps": config.steps,
            "max_inventory": config.max_inventory,
            "order_size": config.order_size,
            "fee": config.fee,
            "max_gap_ms": max_gap_ms,
        },
        "scenarios": [
            _scenario(books, policies, config, delay, age, max_gap_ms) for delay, age in grid
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path, help="one token in BookSnapshot JSONL format")
    parser.add_argument("--model", type=Path, help="optional saved Q, DQN or PPO policy JSON")
    parser.add_argument("--steps", type=int, help="session clock horizon, defaults to model or 60")
    parser.add_argument("--latency-ms", nargs="+", type=int, default=LATENCIES)
    parser.add_argument("--max-age-ms", nargs="+", type=int, default=MAX_AGES)
    parser.add_argument("--max-gap-ms", type=int, default=MAX_GAP)
    args = parser.parse_args(argv)
    try:
        output = analyze(**vars(args))
        print(json.dumps(output, allow_nan=False, separators=(",", ":")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
