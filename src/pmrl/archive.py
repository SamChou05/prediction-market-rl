"""Convert the pinned five-minute PolyOrderbooks archive to contiguous Up-token tapes."""

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from datetime import datetime
from itertools import batched, groupby
from operator import itemgetter
from pathlib import Path

import httpx

from pmrl.replay import validate_snapshot
from pmrl.spec import BookSnapshot

FILENAME = "updown_5m.parquet"
URL = f"https://zenodo.org/api/records/22084977/files/{FILENAME}/content"
SIZE = 14_249_234
SHA256 = "166822b28caa160bb8321c548a8d2ef02b15ae0f06975dd05fced7f4ae118d11"
GAMMA = "https://gamma-api.polymarket.com/markets"
# Canonical public market metadata, including resolutions, checked 2026-12-27 UTC.
REFERENCE_SHA256 = "00200a2262d0b32ce92f959c25f6a8fc258653127f08a917ce6269981e10fef1"


def _get(client: httpx.Client, url: str, limit: int, **kwargs) -> bytes:
    data = bytearray()
    with client.stream("GET", url, headers={"Accept-Encoding": "identity"}, **kwargs) as response:
        response.raise_for_status()
        for chunk in response.iter_raw(chunk_size=65_536):
            if len(data) + len(chunk) > limit:
                raise ValueError(f"{url} exceeds byte limit")
            data.extend(chunk)
    return bytes(data)


def _save(path: Path, data: bytes) -> None:
    if path.exists() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def _cache(path: Path, offline: bool) -> None:
    if path.exists():
        with path.open("rb") as stream:
            data = stream.read(SIZE + 1)
    elif offline:
        raise FileNotFoundError(f"missing cached archive at {path}")
    else:
        with httpx.Client(timeout=45) as client:
            data = _get(client, URL, SIZE)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("archive size or SHA-256 mismatch")
    _save(path, data)


def _reference(entry: dict) -> dict:
    labels = json.loads(entry["outcomes"])
    prices = json.loads(entry["outcomePrices"])
    tokens = json.loads(entry["clobTokenIds"])
    if (
        entry["closed"] is not True
        or entry["umaResolutionStatus"] != "resolved"
        or labels != ["Up", "Down"]
        or sorted(prices) != ["0", "1"]
        or len(tokens) != 2
    ):
        raise ValueError(f"ambiguous Gamma resolution for {entry['slug']}")
    return {
        "market_id": entry["id"],
        "event_id": entry["events"][0]["id"],
        "token_id": tokens[0],
        "session_start_ms": int(datetime.fromisoformat(entry["eventStartTime"]).timestamp() * 1000),
        "session_end_ms": int(datetime.fromisoformat(entry["endDate"]).timestamp() * 1000),
        "settlement": int(prices[0]),
    }


def _markets(slugs: list[str], manifest: Path, offline: bool) -> dict:
    if manifest.exists():
        markets = json.loads(manifest.read_bytes())["markets"]
    elif offline:
        raise FileNotFoundError(f"missing cached reference at {manifest}")
    else:
        markets = {}
        with httpx.Client(timeout=20) as client:
            for batch in batched(slugs, 40):
                params = {"closed": "true", "limit": len(batch), "slug": list(batch)}
                for entry in json.loads(_get(client, GAMMA, 700_000, params=params)):
                    slug = entry["slug"]
                    if slug not in batch or slug in markets:
                        raise ValueError("unexpected or duplicate Gamma market")
                    markets[slug] = _reference(entry)
    encoded = json.dumps(markets, sort_keys=True, separators=(",", ":")).encode()
    if sorted(markets) != slugs or hashlib.sha256(encoded).hexdigest() != REFERENCE_SHA256:
        raise ValueError("market identities, times or resolutions differ from the pinned reference")
    return markets


def _rows(connection, path: Path) -> Iterator[dict]:
    # Never select the Parquet winner columns. Preserve source order within each market.
    cursor = connection.execute(
        """
        SELECT market_slug, coin, contract_length, token_id,
               epoch_us(market_end_at) AS end_us, epoch_us(captured_at) AS capture_us,
               seconds_to_close, bid_prices, bid_sizes, ask_prices, ask_sizes,
               best_bid, best_ask, crossed
        FROM read_parquet(?, file_row_number=true) WHERE outcome='Up'
        ORDER BY market_slug, file_row_number
        """,
        [str(path)],
    )
    names = [col[0] for col in cursor.description]
    while batch := cursor.fetchmany(512):
        for values in batch:
            yield dict(zip(names, values, strict=True))


def _tick(prices: list[float], sizes: list[float], *, bid: bool) -> float:
    """Infer the coarsest supported grid compatible with this side right now."""
    tick = 0.01
    previous = 1.0 if bid else 0.0
    for price, size in zip(prices, sizes, strict=True):
        ordered = 0 < price < previous if bid else previous < price < 1
        if not ordered or not math.isfinite(size) or size <= 0:
            raise ValueError("invalid price ladder")
        mills = round(price * 1000)
        if abs(price * 1000 - mills) > 1e-7:
            raise ValueError("price off both supported grids")
        if mills % 10:
            tick = 0.001
        previous = price
    return tick


def _book(row: dict, timestamp_ms: int) -> BookSnapshot:
    bids, asks = row["bid_prices"], row["ask_prices"]
    if row["best_bid"] != bids[0] or row["best_ask"] != asks[0] or row["crossed"] is not False:
        raise ValueError("inconsistent book")
    tick = min(
        _tick(bids, row["bid_sizes"], bid=True),
        _tick(asks, row["ask_sizes"], bid=False),
    )
    book = BookSnapshot(
        timestamp_ms,
        row["token_id"],
        bids[0],
        asks[0],
        row["bid_sizes"][0],
        row["ask_sizes"][0],
        tick,
    )
    validate_snapshot(book)
    return book


def _segments(rows: Iterable[dict], market: dict, counts: Counter) -> Iterator[list[BookSnapshot]]:
    start = market["session_start_ms"]
    end = market["session_end_ms"]
    current: list[BookSnapshot] = []
    last_seen = -1
    for row in rows:
        counts["up_rows"] += 1
        if (
            row["contract_length"] != "5m"
            or row["market_slug"] != f"{row['coin']}-updown-5m-{start // 1000}"
            or row["token_id"] != market["token_id"]
            or row["end_us"] != end * 1000
            or end - start != 300_000
        ):
            raise ValueError("inconsistent market identity or session boundary")

        capture = row["capture_us"]
        book = None
        if capture is None or capture % 1_000_000:
            counts["invalid_time"] += 1
        elif capture < start * 1000:
            counts["before_open"] += 1
        elif capture >= end * 1000:
            counts["at_or_after_close"] += 1
        elif capture <= last_seen:
            counts["non_increasing"] += 1
        else:
            last_seen = capture
            if row["seconds_to_close"] != (end * 1000 - capture) // 1_000_000:
                counts["invalid_time"] += 1
            elif not row["bid_prices"] or not row["ask_prices"]:
                counts["missing_side"] += 1
            elif row["crossed"]:
                counts["locked_or_crossed"] += 1
            else:
                try:
                    book = _book(row, capture // 1000)
                except (TypeError, ValueError, OverflowError):
                    counts["invalid_book"] += 1

        if current and book is not None:
            if book.timestamp_ms != current[-1].timestamp_ms + 1000:
                counts["gaps"] += 1
            elif book.tick_size != current[-1].tick_size:
                counts["tick_changes"] += 1
            else:
                current.append(book)
                continue
        if current:
            yield current
        current = [book] if book is not None else []
    if current:
        yield current


def _convert(root: Path, rows: Iterable[dict], markets: dict) -> tuple[list[dict], dict]:
    counts = Counter()
    tapes = []
    for slug, group in groupby(rows, key=itemgetter("market_slug")):
        market = markets[slug]
        index = 0
        for segment in _segments(group, market, counts):
            if len(segment) == 1:
                counts["singletons"] += 1
                continue  # No observed interval to replay.
            index += 1
            path = Path("tapes") / f"{slug}-{index:03}.jsonl"
            text = "".join(json.dumps(asdict(b), allow_nan=False) + "\n" for b in segment)
            _save(root / path, text.encode())
            first = segment[0].timestamp_ms
            counts["written_rows"] += len(segment)
            tapes.append(
                {
                    "path": str(path),
                    "market_slug": slug,
                    "underlying": slug.split("-")[0],
                    "market_id": market["market_id"],
                    "event_id": market["event_id"],
                    "token_id": market["token_id"],
                    "session_start_ms": market["session_start_ms"],
                    "session_end_ms": market["session_end_ms"],
                    "offset_steps": (first - market["session_start_ms"]) // 1000,
                    "start_ms": first,
                    "end_ms": segment[-1].timestamp_ms,
                    "rows": len(segment),
                    "tick_size": segment[0].tick_size,
                }
            )
    tapes.sort(key=lambda t: (t["session_start_ms"], t["market_slug"], t["start_ms"]))
    counts["markets_with_tapes"] = len({t["market_slug"] for t in tapes})
    counts["segments"] = len(tapes)
    return tapes, dict(counts)


def prepare(root: Path, *, offline: bool = False) -> dict:
    """Verify the local file and reference, then convert without evaluating a policy."""
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "install the archive extra with uv sync --locked --extra archive"
        ) from exc

    path = root / "raw" / FILENAME
    manifest = root / "manifest.json"
    _cache(path, offline)
    config = {
        "threads": 1,
        "autoload_known_extensions": False,
        "autoinstall_known_extensions": False,
    }
    with duckdb.connect(":memory:", config=config) as db:
        records = db.execute(
            "SELECT DISTINCT market_slug FROM read_parquet(?) ORDER BY market_slug", [str(path)]
        ).fetchall()
        markets = _markets([slug for (slug,) in records], manifest, offline)
        tapes, counts = _convert(root, _rows(db, path), markets)
    result = {
        "attribution": "PolyOrderbooks, Polymarket Crypto Up/Down Order Books, v1.0.1",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "source": URL,
        "sha256": SHA256,
        "changes": "Up only, in-session top of book, inferred ticks, contiguous 1-second segments",
        "reference": GAMMA,
        "reference_sha256": REFERENCE_SHA256,
        "counts": {"markets": len(markets), **counts},
        "markets": markets,
        "tapes": tapes,
    }
    _save(manifest, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/archive"))
    parser.add_argument("--offline", action="store_true", help="require cached file and manifest")
    args = parser.parse_args()
    try:
        manifest = prepare(args.output, offline=args.offline)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        httpx.HTTPError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest["counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
