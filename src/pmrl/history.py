"""Build single-token replay tapes from the pinned PolyOrderbooks BTC sample."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

from pmrl.replay import validate_snapshot
from pmrl.spec import BookSnapshot

REVISION = "25d091ea919f44c479f6eb1871a2062d64a779ca"
FILENAME = "polymarket_btc_5min_l2.jsonl"
URL = (
    "https://huggingface.co/datasets/polyorderbooks/polymarket-btc-5min-historical-l2/"
    f"resolve/{REVISION}/{FILENAME}"
)
SIZE = 2_010_996
SHA256 = "d6cfc0e388f31d810b752c67f2e363150330cb422915fd107503268a5ca3e6c2"
TICK = 0.01  # Assumption for this sample. The archive omits historical tick changes.
type Key = tuple[str, str]  # market ID, contract leg (yes or no)
type Segments = dict[Key, list[list[BookSnapshot]]]


def _verify(chunks: Iterable[bytes]) -> bytes:
    data = bytearray()
    for chunk in chunks:
        if len(data) + len(chunk) > SIZE:
            raise ValueError("sample exceeds the pinned byte limit")
        data.extend(chunk)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("sample size or SHA-256 mismatch")
    return bytes(data)


def sample(path: Path, *, offline: bool = False) -> bytes:
    """Verify every cache read. Only persist a complete, verified download."""
    if path.exists():
        with path.open("rb") as stream:
            return _verify(iter(lambda: stream.read(32_768), b""))
    if offline:
        raise FileNotFoundError(f"missing offline sample at {path}")
    with httpx.Client(timeout=20, follow_redirects=True, max_redirects=3) as client:
        with client.stream("GET", URL, headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            data = _verify(response.iter_raw(chunk_size=32_768))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    return data


def _best(levels: list[dict], *, bid: bool) -> tuple[float, float]:
    if not isinstance(levels, list) or not levels:
        raise ValueError("missing ladder")
    sizes = {}
    for level in levels:
        price, size = level["price"], level["size"]
        if type(price) not in (float, int) or not 0 < price < 1 or price in sizes:
            raise ValueError("invalid or duplicate level price")
        if type(size) not in (float, int) or not 0 < size < 1e308:
            raise ValueError("invalid level size")
        sizes[price] = size
    best = max(sizes) if bid else min(sizes)
    return best, sizes[best]


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise ValueError("expected a decimal string ID")
    if len(value) > 78 or not 0 < int(value) < 2**256:
        raise ValueError("ID outside the valid range")
    return value


def _snapshot(row: dict) -> BookSnapshot:
    token = _identifier(row["token_id"])
    when = datetime.strptime(row["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    bid, bid_size = _best(row["bids"], bid=True)
    ask, ask_size = _best(row["asks"], bid=False)
    if bid != row["best_bid"] or ask != row["best_ask"]:
        raise ValueError("reported prices disagree with the ladders")
    book = BookSnapshot(int(when.timestamp()) * 1000, token, bid, ask, bid_size, ask_size, TICK)
    validate_snapshot(book)
    return book


def split_books(lines: Iterable[bytes]) -> tuple[Segments, Counter[str]]:
    """Preserve arrival order. Never carry an open quote across a bad row or missing second."""
    tapes: Segments = defaultdict(list)
    active: set[Key] = set()
    counts = Counter()
    for line in lines:
        counts["rows"] += 1
        try:
            row = json.loads(line)
            market, leg = _identifier(row["market_id"]), row["outcome"]
            if leg not in ("Yes", "No"):
                raise ValueError("unknown leg")
        except (KeyError, TypeError, ValueError):
            active.clear()  # Cannot safely attribute a corrupt row to any particular tape.
            counts["invalid"] += 1
            continue

        key = market, leg.lower()
        try:
            book = _snapshot(row)
        except (KeyError, TypeError, ValueError, OverflowError):
            active.discard(key)
            one_sided = (row.get("bids") == []) != (row.get("asks") == [])
            counts["one_sided" if one_sided else "invalid"] += 1
            continue

        segments = tapes[key]
        if segments:
            previous = segments[-1][-1]
            if previous.token_id != book.token_id:
                raise ValueError(f"conflicting token IDs for {key}")
            elapsed = book.timestamp_ms - previous.timestamp_ms
            if elapsed <= 0:
                counts["non_increasing"] += 1
                active.discard(key)
                continue
            if elapsed != 1000 and key in active:
                counts["gaps"] += 1
                active.discard(key)
        if key not in active:
            segments.append([])
            active.add(key)
        segments[-1].append(book)
        counts["accepted"] += 1
    return dict(tapes), counts


def _save(path: Path, data: bytes) -> None:
    if path.exists() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    with path.open("xb") as stream:
        stream.write(data)


def prepare(root: Path, *, offline: bool = False) -> dict:
    """Make deterministic tapes and a provenance manifest. Keep raw data separate."""
    data = sample(root / "raw" / FILENAME, offline=offline)
    tapes, counts = split_books(data.splitlines())
    if not tapes:
        raise ValueError("no usable books")
    files = []
    for (market, leg), segments in sorted(tapes.items()):
        for index, books in enumerate(segments, 1):
            path = root / f"{market}-{leg}-{index:03}.jsonl"
            # Each segment is contiguous by construction. Preserve the original tape schema.
            rows = [{k: v for k, v in asdict(b).items() if k != "gap_before"} for b in books]
            text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
            _save(path, text.encode())
            files.append({"path": path.name, "token_id": books[0].token_id, "rows": len(books)})
    manifest = {
        "source": URL,
        "sha256": SHA256,
        "attribution": "PolyOrderbooks, Polymarket BTC 5-Minute Historical L2 Order Books",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "changes": "Top of book per token, UTC milliseconds, split at invalid or missing rows",
        "assumed_tick_size": TICK,
        "counts": dict(counts),
        "tapes": files,
    }
    _save(root / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/history"))
    parser.add_argument("--offline", action="store_true", help="require a verified cached sample")
    args = parser.parse_args()
    try:
        manifest = prepare(args.output, offline=args.offline)
    except (OSError, ValueError, httpx.HTTPError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
