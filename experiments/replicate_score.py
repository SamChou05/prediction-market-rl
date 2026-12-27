"""Evaluate the frozen PPO replication on paired default and stress scenarios."""

import argparse
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from pmrl.agents import baseline, load
from pmrl.evaluation import evaluate
from pmrl.spec import MarketConfig

if __package__:
    from . import fit, replicate_fit, replicate_stats, score
else:
    import fit
    import replicate_fit
    import replicate_stats
    import score

_DEFAULT = range(800_000, 810_000)
_MATCHED = _DEFAULT[:2500]
_STRESS = {"adverse_selection": 0.80, "fee": 0.005, "volatility": 0.20}
_SETTINGS = {
    "default": {},
    "selection": {"adverse_selection": _STRESS["adverse_selection"]},
    "fee": {"fee": _STRESS["fee"]},
    "news": {"volatility": _STRESS["volatility"]},
    "combined": _STRESS,
}


def _models(root):
    models, hashes, settings = {}, {}, None
    budget = replicate_fit.BUDGET
    for mode, seed in product(replicate_fit.MODES, replicate_fit.SEEDS):
        path = fit.checkpoint(root / mode, "ppo", budget, seed)
        model = load(path)
        meta = model.metadata
        if (
            (meta["algorithm"], meta["seed"], meta.get("reward_mode", "binary"))
            != ("ppo", seed, mode)
            or (meta["actual_steps"], meta["requested_steps"]) != (budget, budget)
            or MarketConfig(**meta["config"]) != MarketConfig()
        ):
            raise ValueError(f"Wrong model for this job: {path}")
        details = {key: meta[key] for key in ("hyperparameters", "versions")}
        if settings is None:
            settings = details
        elif settings != details:
            raise ValueError("Different settings or package versions across fits")
        models[f"{mode}-{seed}"] = model
        hashes[str(path.relative_to(root))] = score._sha256(path)
    for mode in replicate_fit.MODES:
        if any(
            str(path.relative_to(root)) not in hashes
            for path in (root / mode / "models").glob("*.json")
        ):
            raise ValueError(f"Unexpected extra {mode} model")
    return models, hashes, settings


def _sources():
    here = Path(__file__).resolve().parent
    return {
        file.name: score._sha256(file)
        for file in (
            Path(__file__),
            Path(replicate_fit.__file__),
            Path(replicate_stats.__file__),
            Path(fit.__file__),
            Path(score.__file__),
            here / "replication-protocol.md",
            here.parent / "uv.lock",
        )
    }


def run(root: Path, phase: str) -> None:
    dest = root / "scores" / phase
    if dest.exists():
        raise FileExistsError(f"Scores already exist: {dest}")
    models, hashes, settings = _models(root)
    sources = _sources()
    for name in _SETTINGS:
        prior = dest.parent / name / "summary.json"
        if prior.exists():
            recorded = json.loads(prior.read_text())["sha256"]
            if recorded["models"] != hashes or recorded["sources"] != sources:
                raise ValueError("Models or experiment files changed between scores")
    policies = {"idle": baseline("idle"), "inventory": baseline("inventory")} | models
    scenarios = _DEFAULT if phase == "default" else _MATCHED
    config = MarketConfig(**_SETTINGS[phase])
    print(f"Scoring {phase} on {len(scenarios)} scenarios × {len(policies)} policies", flush=True)
    results = evaluate(policies, config, scenarios)
    summary = replicate_stats.aggregate(results, scenarios)
    if phase == "default":
        matched = {name: episodes[: len(_MATCHED)] for name, episodes in results.items()}
        summary["matched_subset"] = replicate_stats.aggregate(matched, _MATCHED)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp)
        csv_path = folder / "episodes.csv"
        score._write_csv(csv_path, results, models)
        summary.update(
            schema_version=1,
            phase=phase,
            training_steps=replicate_fit.BUDGET,
            training_settings=settings,
            training_config=asdict(MarketConfig()),
            config=asdict(config),
            evaluation_reward="binary",
            first_scenario=scenarios[0],
            last_scenario=scenarios[-1],
            sha256={"models": hashes, "sources": sources, "episodes.csv": score._sha256(csv_path)},
        )
        (folder / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        folder.rename(dest)
    print(f"Saved {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/replication"))
    parser.add_argument("--phase", choices=_SETTINGS)
    args = parser.parse_args()
    try:
        for phase in [args.phase] if args.phase else _SETTINGS:
            run(args.root, phase)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
