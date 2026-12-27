"""Compare training rewards on fresh binary settlements, one matched budget at a time."""

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pmrl.evaluation import Episode, episode_rows, evaluate, paired_delta, report, summarize
from pmrl.rewards import REWARD_MODES
from pmrl.spec import MarketConfig

if __package__:
    from . import fit, score
else:  # python experiments/reward_score.py
    import fit
    import score

_SCENARIOS = range(700_000, 702_000)
_MAIN_BUDGET = 131_072


def _label(mode, algorithm, budget, seed):
    return f"{mode}-{score._label(algorithm, budget, seed)}"


def _variation(values):
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
    }


def _matrix(runs, key):
    return np.array([[getattr(e, key) for e in run] for run in runs])


def aggregate(results: Mapping[str, Sequence[Episode]], budget: int) -> dict:
    """Pair each treatment with the same algorithm, budget, fit seed and market."""
    expected = {_label(mode, *job) for mode in REWARD_MODES for job in score._jobs((budget,))}
    if set(results) != expected:
        raise ValueError(
            f"Missing fits {sorted(expected - set(results))}, "
            f"unexpected fits {sorted(set(results) - expected)}"
        )

    # Check the entire panel, including markets across different training seeds.
    first = next(iter(results.values()))
    outcomes = [e.outcome for e in first]
    if len(outcomes) != len(_SCENARIOS) or not set(outcomes) <= {0, 1}:
        raise ValueError("Expected one binary settlement per market")
    pairs = list(zip(_SCENARIOS, outcomes, strict=True))
    for name, run in results.items():
        if [(e.seed, e.outcome) for e in run] != pairs:
            raise ValueError(f"Unpaired or missing scenario in {name}")

    policies = {}
    for algorithm in fit.ALGORITHMS:
        by_seed = {}
        for seed in fit.SEEDS:
            treatments = {
                mode: results[_label(mode, algorithm, budget, seed)] for mode in REWARD_MODES
            }
            by_seed[str(seed)] = report(treatments, reference="binary")["policies"]

        runs_by_mode = {
            mode: [results[_label(mode, algorithm, budget, seed)] for seed in fit.SEEDS]
            for mode in REWARD_MODES
        }
        for mode, runs in runs_by_mode.items():
            # Keep individual losses in the tail. Average across fits only for inference.
            row = summarize([episode for run in runs for episode in run])
            row["episode_rows"] = row.pop("episodes")
            row["scenarios"] = len(pairs)
            row["fits"] = {seed: methods[mode] for seed, methods in by_seed.items()}
            row["fit_variation"] = {}
            for key in ("reward", "pnl"):
                values = _matrix(runs, key)
                reference = _matrix(runs_by_mode["binary"], key)
                row[f"delta_{key}"] = paired_delta(
                    values.mean(axis=0), reference.mean(axis=0), **score._BOOTSTRAP
                )
                row["fit_variation"][key] = _variation(values.mean(axis=1))
                row["fit_variation"][f"delta_{key}"] = _variation((values - reference).mean(axis=1))
            policies[f"{algorithm}-{mode}"] = row
    return {"reference": "binary", "policies": policies}


def _models(root, out, budget):
    policies, hashes, common = {}, {}, None
    for mode in REWARD_MODES:
        source = root if mode == "binary" else out / mode
        models, hashes[mode], settings = score._models(source, (budget,), reward_mode=mode)
        if common is None:
            common = settings
        elif common != settings:
            raise ValueError(f"Training settings for {mode} differ from binary training")
        policies.update({f"{mode}-{name}": model for name, model in models.items()})
    return policies, hashes, common


def _write_csv(path, results, models):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for row in episode_rows(results):
            m = models[row["policy"]].metadata
            row.update(
                reward_mode=m.get("reward_mode", "binary"),
                algorithm=m["algorithm"],
                training_steps=m["actual_steps"],
                training_seed=m["seed"],
            )
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


def run(root: Path, out: Path, budget: int) -> None:
    dest = out / "scores" / str(budget)
    if dest.exists():
        raise FileExistsError(f"Scores already exist: {dest}")
    models, hashes, settings = _models(root, out, budget)
    print(f"Scoring {budget} steps on {len(_SCENARIOS)} markets × {len(models)} fits", flush=True)
    config = MarketConfig()
    # evaluate always uses MarketEnv, with the actual 0/1 payout for every treatment.
    results = evaluate(models, config, _SCENARIOS)
    summary = aggregate(results, budget)
    here = Path(__file__).resolve().parent
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp)
        csv_path = folder / "episodes.csv"
        _write_csv(csv_path, results, models)
        summary.update(
            schema_version=1,
            training_steps=budget,
            main_comparison=budget == _MAIN_BUDGET,
            training_seeds=fit.SEEDS,
            training_settings=settings,
            training_rewards=REWARD_MODES,
            evaluation_reward="binary",
            config=asdict(config),
            dqn_action_seeds={str(s): s + 3 * 2**32 for s in fit.SEEDS},
            first_scenario=_SCENARIOS[0],
            last_scenario=_SCENARIOS[-1],
            bootstrap=score._BOOTSTRAP,
            sha256={
                "models": hashes,
                "episodes.csv": score._sha256(csv_path),
                "reward-protocol.md": score._sha256(here / "reward-protocol.md"),
                "reward_score.py": score._sha256(Path(__file__)),
                "rewards.py": score._sha256(here.parent / "src/pmrl/rewards.py"),
                "score.py": score._sha256(Path(score.__file__)),
                "fit.py": score._sha256(Path(fit.__file__)),
                "uv.lock": score._sha256(here.parent / "uv.lock"),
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
    parser.add_argument("--out", type=Path, default=Path("runs/rewards"))
    parser.add_argument("--budget", type=int, choices=fit.BUDGETS, help="score just one budget")
    args = parser.parse_args(argv)
    try:
        for budget in (args.budget,) if args.budget else fit.BUDGETS:
            run(args.root, args.out, budget)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
