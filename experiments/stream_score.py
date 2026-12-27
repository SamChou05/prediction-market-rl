"""Score completed prospective BTC sessions offline from local frames and outcome sidecars."""

import argparse
import csv
import json
from collections import Counter
from datetime import UTC, datetime, time
from datetime import date as Date
from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from pmrl.agents import baseline, load
from pmrl.prints import print_replay
from pmrl.public import _valid_token
from pmrl.spec import MarketConfig
from pmrl.stream import MAX_BYTES, read_frames

if __package__:
    from .score import _sha256
else:
    from score import _sha256

_DATE = "2026-12-27"
_HOURS = tuple(range(10, 18))
_RULES = ("snapshot", "through", "queue", "front")
_DELAYS = (0, 250, 500)
_CONFIG = MarketConfig(steps=300, order_size=5, max_inventory=25, fee=0)
_HERE = Path(__file__).resolve().parent
_FILL_FIELDS = (
    "fills buy_fills sell_fills filled_shares quotes eligible_quotes max_abs_inventory"
).split()
_MEASURES = [*_FILL_FIELDS, "inventory", "abs_inventory", "marked_pnl"]
_CSV_FIELDS = (
    (
        "hour start token_id status valid_frames usable_intervals trades gaps resolution settlement "
        "first_mid last_mid mid_change last_mark_ms rule latency_ms policy"
    ).split()
    + _MEASURES
    + ["settled_pnl", "eligible_prints", "touch_assisted_fills", "drop_reasons", "snapshot_events"]
)


def _policies():
    policies = {name: baseline(name) for name in ("fixed", "inventory")}
    hashes = {}
    for name in ("q", "dqn", "ppo"):
        path = _HERE.parent / "examples" / "policies" / f"{name}.json"
        model = load(path)
        m = model.metadata
        if (
            (m["algorithm"], m["seed"], m["actual_steps"]) != (name, 11, 1_048_576)
            or m["requested_steps"] != m["actual_steps"]
            or m.get("reward_mode", "binary") != "binary"
            or MarketConfig(**m["config"]) != MarketConfig()
            or (name == "dqn" and m["hyperparameters"].get("action_space_seed") != 11 + 3 * 2**32)
        ):
            raise ValueError(f"Unexpected example policy: {name}")
        policies[name], hashes[name] = model, _sha256(path)
    return policies, hashes


def _outcome(path, token, start):
    if not path.exists():
        return "missing", None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        payout = row["settlement"]
        if (
            row["token_id"] == token
            and type(row["start"]) is int
            and row["start"] == start
            and type(payout) is int
            and payout in (0, 1)
        ):
            return "confirmed", payout
    except (ValueError, KeyError, TypeError):
        pass
    return "invalid", None


def _clock(start):
    return start * 1000, (start + 300) * 1000


def _attempt(root, hour, date=_DATE):
    start = int(datetime.combine(Date.fromisoformat(date), time(hour), tzinfo=UTC).timestamp())
    tape = root / f"{hour:02}.jsonl"
    meta, outcome = (tape.with_suffix(f".{kind}.json") for kind in ("metadata", "outcome"))
    info = {"hour": hour, "start": start, "status": "missing_metadata"}
    if not meta.exists():
        return info, []
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
        if data["status"] != "complete":
            info.update(
                status="failed" if data["status"] == "failed" else "incomplete",
                frames=data.get("frames"),
                error=data.get("error"),
            )
            return info, []
        market = data["market"]
        token = market["token_id"]
        slug = f"btc-updown-5m-{start}"
        if (
            data["requested_seconds"] != 300
            or data.get("slug", slug) != slug
            or market["slug"] != slug
            or not _valid_token(token)
            or any(type(market[k]) is not int for k in ("start_ms", "end_ms"))
            or (market["start_ms"], market["end_ms"]) != _clock(start)
            or not 0 < market["min_size"] <= _CONFIG.order_size
            or not 0 <= data["bytes"] <= MAX_BYTES
        ):
            raise ValueError("market, clock or collection settings disagree")
        info.update(token_id=token, slug=slug)
        frames = list(read_frames(tape)) if tape.exists() else []
        if not frames:
            info.update(status="missing_frames")
            return info, []
        actual = {
            "frames": len(frames),
            "books": sum(f.book is not None for f in frames),
            "trades": sum(len(f.trades) for f in frames),
            "gaps": sum(f.gap_before for f in frames),
            "first_frame_ms": frames[0].timestamp_ms,
            "last_frame_ms": frames[-1].timestamp_ms,
        }
        if len(frames) > 300 or any(
            type(data[k]) is not int or data[k] != v for k, v in actual.items()
        ):
            raise ValueError("frame counts or times disagree with metadata")
        # The same engine determines admissibility and eligible intervals for all rules.
        trace = []
        check = print_replay(
            frames, baseline("idle"), _CONFIG, session_ms=_clock(start), on_step=trace.append
        )
        if check["token_id"] != token:
            raise ValueError("frame token differs from market")
        first = next((r["mark"] for r in trace if r["action"] is not None), None)
        info.update(
            **actual,
            valid_frames=check["decisions"],
            usable_intervals=check["usable_intervals"],
            first_mid=first,
            last_mid=check["mark"],
            last_mark_ms=check["mark_timestamp_ms"],
            mid_change=check["mark"] - first if first is not None else None,
            capture_counts=data.get("counts", {}),
            decoded_bytes=data["bytes"],
        )
        for key in (
            "future_books",
            "stale_books",
            "missing_books",
            "tick_changes",
            "future_source_prints",
            "source_ahead_of_receipt",
        ):
            info[key] = check[key]
        if check["decisions"] < 240 or not check["usable_intervals"]:
            info.update(status="sparse" if check["decisions"] < 240 else "no_intervals")
            return info, []
        info["resolution"], info["settlement"] = _outcome(outcome, token, start)
        info["status"] = "admitted"
        return info, frames
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        info.update(status="invalid", error=str(exc))
        return info, []


def _result(info, frames, rule, delay, name, policy):
    r = print_replay(
        frames,
        policy,
        _CONFIG,
        rule=rule,
        latency_ms=delay,
        session_ms=_clock(info["start"]),
        settlement=info["settlement"],
    )
    if (r["token_id"], r["decisions"], r["usable_intervals"], r["mark"]) != (
        info["token_id"],
        info["valid_frames"],
        info["usable_intervals"],
        info["last_mid"],
    ):
        raise ValueError("Unequal market coverage across execution assumptions")
    position = r["inventory_before_close"]
    return {
        **info,
        "rule": rule,
        "latency_ms": delay,
        "policy": name,
        **{key: r[key] for key in _FILL_FIELDS},
        "eligible_prints": r["eligible_prints"],
        "touch_assisted_fills": r["touch_assisted_fills"],
        "settled_pnl": r["settled_pnl"],
        "inventory": position,
        "abs_inventory": abs(position),
        "marked_pnl": r["mark_to_market_pnl"],
        "drop_reasons": json.dumps(r["drop_reasons"], sort_keys=True),
        "snapshot_events": json.dumps(r["snapshot_events"], sort_keys=True),
    }


def _study(sessions, policies):
    attempts = [info for info, frames in sessions]
    admitted = [(info, frames) for info, frames in sessions if info["status"] == "admitted"]
    for key in ("hour", "start", "token_id"):
        if len({info[key] for info, _ in admitted}) != len(admitted):
            raise ValueError(f"Duplicate session {key}")
    rows = [a for a in attempts if a["status"] != "admitted"]
    groups = []
    for rule, delay, name in product(_RULES, _DELAYS, policies):
        sample = [
            _result(info, frames, rule, delay, name, policies[name]) for info, frames in admitted
        ]
        settled = [r["settled_pnl"] for r in sample if r["settled_pnl"] is not None]
        groups.append(
            {
                "rule": rule,
                "latency_ms": delay,
                "policy": name,
                "events": len(sample),
                "resolved_events": len(settled),
                "mean_settled_pnl": fmean(settled) if settled else None,
                **{f"mean_{k}": fmean(r[k] for r in sample) if sample else None for k in _MEASURES},
            }
        )
        rows.extend(sample)
    return {
        "planned_hours_utc": _HOURS,
        "attempts": attempts,
        "admitted": len(admitted),
        "statuses": dict(Counter(a["status"] for a in attempts)),
        "resolved": sum(a.get("settlement") is not None for a in attempts),
        "order_size": _CONFIG.order_size,
        "max_inventory": _CONFIG.max_inventory,
        "fee": _CONFIG.fee,
        "primary_latency_ms": 250,
        "groups": groups,
    }, rows


def run(root: Path, out: Path, hours=_HOURS, date=_DATE):
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    if Date.fromisoformat(date).isoformat() != date:
        raise ValueError("Expected a UTC date in YYYY-MM-DD form")
    valid = _HOURS if date == _DATE else range(24)
    if not hours or len(set(hours)) != len(hours) or not set(hours) <= set(valid):
        raise ValueError(f"Select distinct UTC hours from {valid[0]} to {valid[-1]}")
    sessions = [_attempt(root, h, date) for h in sorted(hours)]
    policies, hashes = _policies()
    summary, rows = _study(sessions, policies)
    inputs = [
        root / f"{h:02}.{ext}" for h in hours for ext in ("jsonl", "metadata.json", "outcome.json")
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp)
        path = folder / "sessions.csv"
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=_CSV_FIELDS, extrasaction="ignore", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        summary.update(
            schema_version=1,
            date_utc=date,
            full_registered_schedule=date == _DATE and tuple(sorted(hours)) == _HOURS,
            selected_hours_utc=sorted(hours),
            sha256={
                "models": hashes,
                "sessions.csv": _sha256(path),
                "inputs": {p.name: _sha256(p) for p in inputs if p.exists()},
                "stream-protocol.md": _sha256(_HERE / "stream-protocol.md"),
                "stream_score.py": _sha256(Path(__file__)),
            },
        )
        (folder / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        folder.rename(out)
    print(
        f"Saved {len(hours)} attempts, {summary['admitted']} admitted, {summary['resolved']} resolved to {out}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/stream"))
    parser.add_argument("--out", type=Path, default=Path("runs/stream-study"))
    parser.add_argument("--date", default=_DATE, metavar="YYYY-MM-DD", help="UTC session date")
    parser.add_argument(
        "--hours", nargs="+", type=int, default=_HOURS, help="UTC hours, default 10–17"
    )
    args = parser.parse_args(argv)
    try:
        run(**vars(args))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
