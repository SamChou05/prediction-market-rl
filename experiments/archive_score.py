"""Score the frozen archive protocol offline, once per Up market and fit."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

from pmrl import archive
from pmrl.agents import baseline
from pmrl.replay import ReplayEngine, read_books
from pmrl.spec import BookSnapshot, MarketConfig, Policy

if __package__:
    from . import fit, score
else:  # python experiments/archive_score.py
    import fit
    import score

_RULES = ("idle", "fixed", "inventory")
_COUNTS = (471, 320)  # All markets, then markets with at least one usable interval.
_CONFIG = MarketConfig(steps=300, max_inventory=5, order_size=1, fee=0)
_FEE = 0.005
_MEASURES = (
    "settled_pnl",
    "marked_pnl",
    "settled_pnl_with_fee",
    "fills",
    "no_fill",
    "abs_inventory",
    "inventory",
    "quotes",
    "eligible_quotes",
    "quoted_pairs",
)


def _coverage(manifest: dict) -> tuple[dict, list[dict]]:
    """Keep omitted markets in the audit table, never as artificial zero returns."""
    groups = defaultdict(list)
    for tape in manifest["tapes"]:
        groups[tape["market_slug"]].append(tape)
    markets = manifest["markets"]
    if (len(markets), len(groups)) != _COUNTS or not groups.keys() <= markets.keys():
        raise ValueError("Market coverage differs from the archive protocol")
    coverage = []
    for slug, ref in markets.items():
        segments = groups.get(slug, [])
        n = sum(segment["rows"] for segment in segments)
        coverage.append(
            {
                "market_slug": slug,
                "asset": slug.split("-")[0],
                "session_start_ms": ref["session_start_ms"],
                "session_end_ms": ref["session_end_ms"],
                "status": "included" if segments else "no_contiguous_pair",
                "segments": len(segments),
                "retained_seconds": n,
                "usable_pairs": n - len(segments),
                "retained_150": int(n >= 150),
            }
        )
    coverage.sort(key=lambda row: (row["session_start_ms"], row["market_slug"]))
    if (
        sum(r["retained_seconds"] for r in coverage) != manifest["counts"]["written_rows"]
        or len(manifest["tapes"]) != manifest["counts"]["segments"]
    ):
        raise ValueError("Archive counts disagree with the segment list")
    return groups, coverage


def _books(root: Path, segments: list[dict], reference: dict) -> list[BookSnapshot]:
    """One ordered history. A new segment cancels quotes but retains the position."""
    start, end = reference["session_start_ms"], reference["session_end_ms"]
    if end - start != 300_000:
        raise ValueError("Expected a five-minute session")
    books = []
    for segment in segments:
        part = list(read_books(root / segment["path"]))
        if (
            len(part) < 2
            or len(part) != segment["rows"]
            or part[0].timestamp_ms != segment["start_ms"]
            or part[-1].timestamp_ms != segment["end_ms"]
            or (books and part[0].timestamp_ms <= books[-1].timestamp_ms)
        ):
            raise ValueError(f"Missing or overlapping segment: {segment['path']}")
        for i, book in enumerate(part):
            if (
                book.token_id != reference["token_id"]
                or not start <= book.timestamp_ms < end
                or book.timestamp_ms != segment["start_ms"] + 1000 * i
                or book.tick_size != segment["tick_size"]
                or book.source_ms is not None
                or book.gap_before
            ):
                raise ValueError(f"Invalid Up tape or sampling grid: {segment['path']}")
        if books:
            part[0] = replace(part[0], gap_before=True)
        books.extend(part)
    return books


def _measure(books: list[BookSnapshot], policy: Policy, reference: dict) -> dict:
    clock = (reference["session_start_ms"], reference["session_end_ms"])
    account = ReplayEngine(policy, _CONFIG, max_gap_ms=1000, session_ms=clock)
    previous_sides = quoted_pairs = eligible_quotes = 0
    for book in books:
        row = account.observe(book)
        # The last quotes of each segment never see a usable next observation.
        if previous_sides and not book.gap_before:
            quoted_pairs += 1
            eligible_quotes += previous_sides
        previous_sides = int(row["quote_bid"] is not None) + int(row["quote_ask"] is not None)
    result = account.finish(reference["settlement"])
    inventory = result["inventory_before_close"]
    return {
        "settled_pnl": result["pnl"],
        "marked_pnl": result["mark_to_market_pnl"],
        "settled_pnl_with_fee": result["pnl"] - _FEE * result["filled_shares"],
        "fills": result["fills"],
        "no_fill": int(result["fills"] == 0),
        "abs_inventory": abs(inventory),
        "inventory": inventory,
        "quotes": result["quotes"],
        "eligible_quotes": eligible_quotes,
        "quoted_pairs": quoted_pairs,
    }


def _evaluate(root: Path, manifest: dict, models: dict) -> tuple[list, list, list]:
    groups, coverage = _coverage(manifest)
    policies = {name: baseline(name) for name in _RULES} | models
    raw, averages = [], []
    for market in coverage:
        slug = market["market_slug"]
        if slug not in groups:
            continue
        ref = manifest["markets"][slug]
        books = _books(root, groups[slug], ref)
        metrics = {name: _measure(books, policy, ref) for name, policy in policies.items()}
        common = {
            **market,
            "outcome": ref["settlement"],
            "last_mark_ms": books[-1].timestamp_ms,
            "last_mark": (books[-1].bid + books[-1].ask) / 2,
        }
        families = defaultdict(list)
        for name, values in metrics.items():
            m = models[name].metadata if name in models else {}
            family = m.get("algorithm", name)
            raw.append(
                {
                    **common,
                    "policy": name,
                    "algorithm": family,
                    "training_steps": m.get("actual_steps"),
                    "training_seed": m.get("seed"),
                    **values,
                }
            )
            families[family].append(values)
        # Compute nonlinear measures per fit, then average fits within this one market.
        for name, fits in families.items():
            means = {k: fmean(f[k] for f in fits) for k in _MEASURES}
            deltas = {f"delta_{k}": means[k] - metrics["inventory"][k] for k in _MEASURES}
            averages.append({**common, "policy": name, "fits": len(fits), **means, **deltas})
    return coverage, raw, averages


def _slice(coverage: list[dict], averages: list[dict]) -> dict:
    included = {r["market_slug"] for r in coverage}
    by_policy = defaultdict(list)
    for row in averages:
        if row["market_slug"] in included:
            by_policy[row["policy"]].append(row)
    policies = {}
    for name, rows in by_policy.items():
        if len(rows) != len(included) or {r["market_slug"] for r in rows} != included:
            raise ValueError(f"Missing or duplicate market for {name}")
        values = {}
        for field in _MEASURES:
            label = "no_fill_share" if field == "no_fill" else f"mean_{field}"
            values[label] = fmean(r[field] for r in rows)
            values[f"delta_{field}"] = fmean(r[f"delta_{field}"] for r in rows)
        for field in ("quotes", "eligible_quotes", "quoted_pairs", "fills"):
            # Total for a single fit drawn uniformly, averaged over the frozen fits.
            values[f"total_{field}"] = sum(r[field] for r in rows)
        policies[name] = {"fits": rows[0]["fits"], **values}
    return {
        "markets": len(coverage),
        "windows": len({r["session_start_ms"] for r in coverage}),
        "segments": sum(r["segments"] for r in coverage),
        "retained_seconds": sum(r["retained_seconds"] for r in coverage),
        "median_retained_seconds": median(r["retained_seconds"] for r in coverage)
        if coverage
        else None,
        "usable_pairs": sum(r["usable_pairs"] for r in coverage),
        "policies": policies,
    }


def _summarize(coverage: list[dict], averages: list[dict]) -> dict:
    used = [r for r in coverage if r["status"] == "included"]
    assets = {}
    for asset in sorted({r["asset"] for r in coverage}):
        eligible = [r for r in used if r["asset"] == asset]
        assets[asset] = _slice(eligible, averages)
        assets[asset]["omitted"] = sum(
            r["asset"] == asset and r["status"] != "included" for r in coverage
        )
    return {
        "coverage": {
            "markets": len(coverage),
            "included": len(used),
            "omitted": len(coverage) - len(used),
        },
        "all": _slice(used, averages),
        "retained_150": _slice([r for r in used if r["retained_150"]], averages),
        "by_asset": assets,
        # Every pair has been checked for this spacing and missing server time in _books.
        # The activation inequality is strict. This is a mechanical implication.
        "latency_sensitivity": {
            "method": "derived from receipt spacing and the strict activation inequality",
            "interval_ms": 1000,
            "exchange_timestamps": 0,
            "identical_to_base_ms_inclusive": [0, 999],
            "at_1000_ms_all_policies": {"fills": 0, "settled_pnl": 0, "marked_pnl": 0},
        },
    }


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(archive_dir: Path, root: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    budget = max(fit.BUDGETS)
    models, hashes, settings = score._models(root, (budget,))
    # Regenerate and compare every segment against the pinned raw data and resolutions.
    manifest = archive.prepare(archive_dir, offline=True)
    coverage, raw, averages = _evaluate(archive_dir, manifest, models)
    report = _summarize(coverage, averages)
    here = Path(__file__).resolve().parent
    digests = {
        "models": hashes,
        "manifest.json": score._sha256(archive_dir / "manifest.json"),
        "archive-protocol.md": score._sha256(here / "archive-protocol.md"),
        "protocol.md": score._sha256(here / "protocol.md"),
        "archive_score.py": score._sha256(Path(__file__)),
        "archive.py": score._sha256(Path(archive.__file__)),
        "replay.py": score._sha256(here.parent / "src/pmrl/replay.py"),
        "score.py": score._sha256(Path(score.__file__)),
        "fit.py": score._sha256(Path(fit.__file__)),
        "uv.lock": score._sha256(here.parent / "uv.lock"),
    }
    report.update(
        schema_version=1,
        reference="inventory",
        source={k: v for k, v in manifest.items() if k not in ("markets", "tapes")},
        order_size=_CONFIG.order_size,
        max_inventory=_CONFIG.max_inventory,
        fee=_CONFIG.fee,
        sensitivity_fee_per_share=_FEE,
        training_steps=budget,
        training_seeds=fit.SEEDS,
        training_settings=settings,
        sha256=digests,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp)
        for name, rows in (("coverage", coverage), ("fits", raw), ("markets", averages)):
            path = folder / f"{name}.csv"
            _write(path, rows)
            digests[path.name] = score._sha256(path)
        (folder / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        folder.rename(out)
    print(f"Saved {len(raw)} policy rows for {report['all']['markets']} markets to {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("runs/archive"))
    parser.add_argument("--root", type=Path, default=Path("runs/primary"))
    parser.add_argument("--out", type=Path, default=Path("runs/archive-study"))
    args = parser.parse_args(argv)
    try:
        run(args.archive, args.root, args.out)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
