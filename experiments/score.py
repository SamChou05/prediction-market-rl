"""Score the amended study on fixed, paired scenarios without retraining or selecting fits."""

import argparse
import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pmrl.agents import baseline, load
from pmrl.evaluation import Episode, episode_rows, evaluate, paired_delta, report, summarize
from pmrl.spec import MarketConfig

if __package__:
    from . import fit
else:  # python experiments/score.py
    import fit

_PHASES = {
    "validation": (range(200_000, 202_000), {}),
    "default": (range(300_000, 305_000), {}),
    "selection": (range(400_000, 402_000), {"adverse_selection": 0.80}),
    "fee": (range(500_000, 502_000), {"fee": 0.005}),
    "news": (range(600_000, 602_000), {"volatility": 0.20}),
}
_RULES = ("idle", "random", "fixed", "inventory")
_RANDOM_SEED = 314
_BOOTSTRAP = {"resamples": 2000, "seed": 7301}


def _jobs(budgets):
    jobs = list(product(fit.ALGORITHMS, budgets, fit.SEEDS))
    if not jobs or len(jobs) != len(set(jobs)) or not set(budgets) <= set(fit.BUDGETS):
        raise ValueError("Expected unique training jobs at prespecified budgets")
    return jobs


def _label(algorithm, steps, seed):
    return fit.checkpoint(Path(), algorithm, steps, seed).stem


def aggregate(results: Mapping[str, Sequence[Episode]], budgets: Sequence[int]) -> dict:
    """Combine full evaluate() output, keyed by control name or checkpoint stem."""
    expected = set(_RULES) | {_label(*job) for job in _jobs(budgets)}
    if set(results) != expected:
        raise ValueError(
            f"Missing policies {sorted(expected - set(results))}, "
            f"unexpected policies {sorted(set(results) - expected)}"
        )

    # report rejects duplicate scenario seeds and mismatched seeds/outcomes/order.
    individual = report(results, reference="inventory")["policies"]
    reference = results["inventory"]
    policies = {name: individual[name] for name in _RULES}
    for algorithm, steps in product(fit.ALGORITHMS, budgets):
        names = [_label(algorithm, steps, seed) for seed in fit.SEEDS]
        runs = [results[name] for name in names]
        # Tail risk describes one fit drawn uniformly, not an ensemble portfolio.
        row = summarize([episode for run in runs for episode in run])
        row["fits"] = {str(s): individual[n] for s, n in zip(fit.SEEDS, names, strict=True)}
        row["fit_variation"] = {}
        for key in ("reward", "pnl"):
            matrix = np.array([[getattr(e, key) for e in run] for run in runs])
            # Resample N markets, never N x fits independent observations.
            row[f"delta_{key}"] = paired_delta(
                matrix.mean(axis=0), np.array([getattr(e, key) for e in reference]), **_BOOTSTRAP
            )
            means = matrix.mean(axis=1)
            row["fit_variation"][key] = {
                "min": float(means.min()),
                "max": float(means.max()),
                "sd": float(means.std(ddof=1)) if len(runs) > 1 else None,
            }
        policies[f"{algorithm}-{steps}"] = row

    for row in policies.values():
        row["episode_rows"] = row.pop("episodes")
        row["scenarios"] = len(reference)
    return {"reference": "inventory", "policies": policies}


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _models(root, budgets, reward_mode="binary"):
    expected = {fit.checkpoint(root, *job) for job in _jobs(fit.BUDGETS)}
    extras = set((root / "models").glob("*.json")) - expected
    if extras:
        raise ValueError(f"Unexpected or duplicate checkpoint files: {sorted(extras)}")
    models, manifest, settings = {}, {}, {}
    for algorithm, steps, seed in _jobs(budgets):
        path = fit.checkpoint(root, algorithm, steps, seed)
        model = load(path)
        m = model.metadata
        if (m["algorithm"], m["requested_steps"], m["actual_steps"], m["seed"]) != (
            algorithm,
            steps,
            steps,
            seed,
        ) or MarketConfig(**m["config"]) != MarketConfig():
            raise ValueError(f"Checkpoint does not match training job: {path}")

        if m.get("reward_mode", "binary") != reward_mode:
            raise ValueError(f"Unexpected training reward mode in {path}")
        parameters = m["hyperparameters"].copy()
        if algorithm == "dqn":
            action_seed = parameters.pop("action_space_seed", None)
            if type(action_seed) is not int or action_seed != seed + 3 * 2**32:
                raise ValueError(f"Expected amended DQN action seed in {path}")
        common = {"hyperparameters": parameters, "versions": m["versions"]}
        if settings.setdefault(algorithm, common) != common:
            raise ValueError(f"Mixed training settings or versions for {algorithm}: {path}")
        models[path.stem] = model
        manifest[str(path.relative_to(root))] = _sha256(path)

    # Runs may be scored phase by phase. Keep the main fits fixed across phases.
    for name in _PHASES:
        prior = root / "scores" / name / "summary.json"
        if prior.exists():
            recorded = json.loads(prior.read_text(encoding="utf-8"))["sha256"]["models"]
            if any(recorded[p] != manifest[p] for p in recorded.keys() & manifest.keys()):
                raise ValueError(f"Checkpoint changed since scoring {name}")
    return models, manifest, settings


def _write_csv(path, results, models):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for row in episode_rows(results):
            model = models.get(row["policy"])
            metadata = model.metadata if model is not None else {}
            row.update(
                algorithm=metadata.get("algorithm", row["policy"]),
                training_steps=metadata.get("actual_steps"),
                training_seed=metadata.get("seed"),
            )
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


def _score(root: Path, phase: str) -> None:
    dest = root / "scores" / phase
    if dest.exists():
        raise FileExistsError(f"Scores already exist: {dest}")
    seeds, overrides = _PHASES[phase]
    config = MarketConfig(**overrides)
    budgets = fit.BUDGETS if phase == "validation" else (max(fit.BUDGETS),)
    models, hashes, settings = _models(root, budgets)
    policies = {name: baseline(name, _RANDOM_SEED) for name in _RULES} | models
    print(f"Scoring {phase} on {len(seeds)} scenarios × {len(policies)} policies", flush=True)
    results = evaluate(policies, config, seeds)
    summary = aggregate(results, budgets)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp)
        csv_path = folder / "episodes.csv"
        _write_csv(csv_path, results, models)
        summary.update(
            schema_version=1,
            phase=phase,
            config=asdict(config),
            budgets=budgets,
            training_seeds=fit.SEEDS,
            training_config=asdict(MarketConfig()),
            training_settings=settings,
            dqn_action_seeds={str(s): s + 3 * 2**32 for s in fit.SEEDS},
            random_policy_seed=_RANDOM_SEED,
            first_scenario=seeds[0],
            last_scenario=seeds[-1],
            bootstrap=_BOOTSTRAP,
            sha256={
                "models": hashes,
                "episodes.csv": _sha256(csv_path),
                "protocol.md": _sha256(Path(__file__).with_name("protocol.md")),
                "score.py": _sha256(Path(__file__)),
                "fit.py": _sha256(Path(fit.__file__)),
                "uv.lock": _sha256(Path(__file__).resolve().parents[1] / "uv.lock"),
            },
        )
        (folder / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        folder.rename(dest)
    print(f"Saved {dest}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/primary"))
    parser.add_argument("--phase", choices=[*_PHASES, "all"], default="all")
    args = parser.parse_args(argv)
    try:
        for phase in _PHASES if args.phase == "all" else (args.phase,):
            _score(args.root, phase)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
