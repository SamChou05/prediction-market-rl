"""Train the preregistered study. Each job writes an independent JSON policy."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import product
from pathlib import Path

from pmrl.agents import load, train
from pmrl.spec import MarketConfig

ALGORITHMS = ("q", "dqn", "ppo")
SEEDS = (11, 29, 47, 71, 97)
BUDGETS = (8192, 131072, 1048576)


def checkpoint(root, algorithm, steps, seed):
    return root / "models" / f"{algorithm}-{steps}-{seed}.json"


def fit(root, algorithm, steps, seed, reward_mode="binary"):
    dest = checkpoint(root, algorithm, steps, seed)
    start = time.monotonic()
    status = "resumed"
    config = MarketConfig()
    if not dest.exists():
        model = train(algorithm, config, steps, seed, reward_mode=reward_mode)
        model.save(dest)
        status = "trained"
    loaded = load(dest)
    m = loaded.metadata
    if (m["algorithm"], m["requested_steps"], m["actual_steps"], m["seed"]) != (
        algorithm,
        steps,
        steps,
        seed,
    ) or MarketConfig(**m["config"]) != config:
        raise ValueError(f"Incompatible model at {dest}")
    if m.get("reward_mode", "binary") != reward_mode:
        raise ValueError(f"Different training reward mode at {dest}")
    if algorithm == "dqn" and m["hyperparameters"].get("action_space_seed") != seed + 3 * 2**32:
        raise ValueError(f"Pre-amendment DQN at {dest}. Use a fresh output directory.")
    if any(version(name) != recorded for name, recorded in m["versions"].items()):
        raise ValueError(f"Package versions have changed since {dest} was created")
    return f"{status} {dest.name} in {time.monotonic() - start:.1f}s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
    parser.add_argument(
        "--reward-mode", choices=("binary", "posterior", "innovation"), default="binary"
    )
    args = parser.parse_args()
    if len(set(args.algorithms)) != len(args.algorithms):
        parser.error("choose each algorithm at most once")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(fit, args.out, algorithm, steps, seed, args.reward_mode)
            for steps, seed, algorithm in product(BUDGETS, SEEDS, args.algorithms)
        ]
        for i, job in enumerate(jobs, start=1):
            result = job.result()
            print(datetime.now(UTC).isoformat(), f"{i}/{len(jobs)}", result, flush=True)


if __name__ == "__main__":
    main()
