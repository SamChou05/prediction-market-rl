"""Count price moves and timing coverage in one closed five-second JSONL tape.

A strict cross compares opposite best prices at the two endpoints. It is not a
fill. A tape alone cannot reveal failed polls before its first or after its last row.
"""

import argparse
import json
from itertools import pairwise
from pathlib import Path

from pmrl.replay import read_books
from pmrl.spec import BookSnapshot

if __package__:
    from . import field
else:
    import field

type Pair = tuple[BookSnapshot, BookSnapshot]


def _counts(pairs: list[Pair]) -> dict[str, int]:
    changes = crosses = 0
    for old, new in pairs:
        changes += (old.bid, old.ask) != (new.bid, new.ask)
        half_tick = min(old.tick_size, new.tick_size) / 2
        crosses += new.ask < old.bid - half_tick or new.bid > old.ask + half_tick
    return {"pairs": len(pairs), "price_changes": changes, "strict_crosses": crosses}


def _coverage(books: list[BookSnapshot], contiguous: list[Pair], age_ms: int) -> dict:
    # Mirror ReplayEngine's watermark, including stale rows and receipt fallback.
    fresh = set()
    watermark = -1
    for book in books:
        source = book.source_ms
        if source is not None:
            watermark = max(watermark, source)
            if source < watermark or book.timestamp_ms - source > age_ms:
                continue
        fresh.add(book.timestamp_ms)

    usable = [
        (old, new)
        for old, new in contiguous
        if old.timestamp_ms in fresh
        and new.timestamp_ms in fresh
        and old.tick_size == new.tick_size
    ]
    by_latency = []
    for delay in field.LATENCIES:
        timely = []
        for old, new in usable:
            event = new.source_ms if new.source_ms is not None else new.timestamp_ms
            if event > old.timestamp_ms + delay:
                timely.append((old, new))
        by_latency.append({"latency_ms": delay, **_counts(timely)})
    return {
        "max_age_ms": age_ms,
        "fresh_rows": len(fresh),
        "fresh_contiguous": _counts(usable),
        "by_latency": by_latency,
    }


def analyze(tape: Path) -> dict:
    books = list(read_books(tape))
    if not books:
        raise ValueError("empty tape")
    gaps, contiguous = [], []
    for old, new in pairwise(books):
        gap = new.gap_before or new.timestamp_ms - old.timestamp_ms > field.MAX_GAP
        (gaps if gap else contiguous).append((old, new))
    return {
        "schema_version": 1,
        "max_gap_ms": field.MAX_GAP,
        "tape": field._quality(books, field.MAX_GAP),
        "gaps": _counts(gaps),
        "contiguous": _counts(contiguous),
        "age_limits": [_coverage(books, contiguous, age) for age in field.MAX_AGES],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(analyze(args.tape), allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
