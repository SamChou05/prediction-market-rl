"""Exploratory sensitivity to already-received events stamped after frame close."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from pmrl.flow import Frame

if __package__:
    from . import stream_score as study
else:
    import stream_score as study


def cap_forward_stamps(frame: Frame) -> Frame:
    """Cap source time at receipt for this alternative execution screen only.

    Both timestamps must still be later than quote activation. A delayed old
    message keeps its earlier exchange time. No message can move to a new frame.
    """
    stamp = frame.book_source_ms
    if stamp is not None and frame.book_received_ms is not None:
        stamp = min(stamp, frame.book_received_ms)
    return replace(
        frame,
        book_source_ms=stamp,
        trades=tuple(replace(t, source_ms=min(t.source_ms, t.received_ms)) for t in frame.trades),
    )


def run(root: Path, primary: Path, output: Path) -> dict:
    """Retain the exact sessions and original diagnostics of the primary study."""
    base = json.loads((primary / "summary.json").read_text())
    if not base["full_registered_schedule"]:
        raise ValueError("use the full registered schedule")
    for name, digest in base["sha256"]["inputs"].items():
        if Path(name).name != name or study._sha256(root / name) != digest:
            raise ValueError(f"unexpected input or changed recording: {name}")
    sessions = [study._attempt(root, h) for h in study._HOURS]
    if [info for info, _ in sessions] != base["attempts"]:
        raise ValueError("data quality or outcomes changed since the primary comparison")
    policies, hashes = study._policies()
    if hashes != base["sha256"]["models"]:
        raise ValueError("model changed since the primary comparison")
    variant = [(info, [cap_forward_stamps(f) for f in frames]) for info, frames in sessions]
    result, _ = study._study(variant, policies)
    if result["admitted"] != base["admitted"] or result["resolved"] != base["resolved"]:
        raise ValueError("different market coverage")
    report = {
        "analysis": "exploratory source timestamp cap at local receipt",
        "original_summary_sha256": study._sha256(primary / "summary.json"),
        "admitted": result["admitted"],
        "resolved": result["resolved"],
        "groups": result["groups"],
    }
    with output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/stream"))
    parser.add_argument("--primary", type=Path, default=Path("runs/stream-study"))
    parser.add_argument("--out", type=Path, default=Path("runs/clock-sensitivity.json"))
    args = parser.parse_args()
    run(args.root, args.primary, args.out)
