"""Exploratory reuse of the historical archive for both sets of frozen PPO fits."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from pmrl import archive

if __package__:
    from . import archive_score, replicate_fit, replicate_score, score
else:
    import archive_score
    import replicate_fit
    import replicate_score
    import score


def compare(folder, manifest, models):
    """Reuse the original grouping, evaluating one PPO treatment at a time."""
    report = {}
    rows = []
    first_coverage = first_rules = None
    for mode in replicate_fit.MODES:
        names = [f"{mode}-{seed}" for seed in replicate_fit.SEEDS]
        subset = {name: models[name] for name in names}
        coverage, raw, means = archive_score._evaluate(folder, manifest, subset)
        controls = [r for r in raw if r["policy"] in archive_score._RULES]
        trained = [r for r in raw if r["policy"] in subset]
        if first_coverage is None:
            first_coverage, first_rules = coverage, controls
            rows.extend(controls)
        elif (first_coverage, first_rules) != (coverage, controls):
            raise ValueError("Coverage or controls changed between treatments")
        rows.extend(trained)
        item = archive_score._summarize(coverage, means)
        item["fits"] = {}
        for name in subset:
            sample = [r for r in trained if r["policy"] == name]
            if (
                len({r["market_slug"] for r in sample}) != len(sample)
                or len(sample) != item["all"]["markets"]
            ):
                raise ValueError(f"Wrong market coverage for {name}")
            item["fits"][name] = {
                field: fmean(r[field] for r in sample)
                for field in ("settled_pnl", "marked_pnl", "fills", "abs_inventory")
            }
        report[mode] = item
    return report, rows


def run(folder, root, out):
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    models, hashes, _ = replicate_score._models(root)
    replication = root / "scores/default/summary.json"
    recorded = json.loads(replication.read_text())["sha256"]["models"]
    if recorded != hashes:
        raise ValueError("Checkpoint set differs from the synthetic replication")
    manifest = archive.prepare(folder, offline=True)
    original = Path(__file__).resolve().parents[1] / "results/metrics/archive.json"
    archive_report = json.loads(original.read_text())
    if score._sha256(folder / "manifest.json") != archive_report["sha256"]["manifest.json"]:
        raise ValueError("Archive differs from the original diagnostic")
    modes, rows = compare(folder, manifest, models)
    for name in archive_score._RULES:
        if modes["binary"]["all"]["policies"][name] != archive_report["all"]["policies"][name]:
            raise ValueError(f"Original {name} result changed")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        target = Path(temp)
        archive_score._write(target / "fits.csv", rows)
        summary = {
            "analysis": "Exploratory replay of the archive used in the first study",
            "treatments": modes,
            "sha256": {
                "models": hashes,
                "replication": score._sha256(replication),
                "original_archive": score._sha256(original),
                "manifest": score._sha256(folder / "manifest.json"),
                "transfer.py": score._sha256(Path(__file__)),
                "archive_score.py": score._sha256(Path(archive_score.__file__)),
                "fits.csv": score._sha256(target / "fits.csv"),
            },
        }
        (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        target.rename(out)
    print(f"Saved {len(rows)} replay rows to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("runs/archive"))
    parser.add_argument("--root", type=Path, default=Path("runs/replication"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfer"))
    args = parser.parse_args()
    run(args.archive, args.root, args.out)
