"""Train the preregistered study. Each job writes an independent JSON policy."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

from pmrl.agents import load, train
from pmrl.spec import MarketConfig

ALGORITHMS = ("q", "dqn", "ppo")
SEEDS = (11, 29, 47, 71, 97)
BUDGETS = (8192, 131072, 1048576)


def checkpoint(root, algorithm, steps, seed):
    return root / "models" / f"{algorithm}-{steps}-{seed}.json"


def fit(root, algorithm, steps, seed):
    dest = checkpoint(root, algorithm, steps, seed)
    start = time.monotonic()
    status = "resumed"
    config = MarketConfig()
    if not dest.exists():
        model = train(algorithm, config, steps, seed)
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
    return f"{status} {dest.name} in {time.monotonic() - start:.1f}s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(fit, args.out, algorithm, steps, seed)
            for steps, seed, algorithm in product(BUDGETS, SEEDS, ALGORITHMS)
        ]
        for i, job in enumerate(jobs, start=1):
            result = job.result()
            print(datetime.now(UTC).isoformat(), f"{i}/{len(jobs)}", result, flush=True)


if __name__ == "__main__":
    main()
