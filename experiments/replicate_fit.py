"""Train twelve matched PPO pairs for the fresh-seed replication."""

import argparse
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

if __package__:
    from .fit import fit
else:
    from fit import fit

SEEDS = tuple(range(101, 113))
BUDGET = 1_048_576
MODES = ("binary", "innovation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/replication"))
    args = parser.parse_args()
    jobs = list(product(SEEDS, MODES))
    for index, (seed, mode) in enumerate(jobs, 1):
        result = fit(args.root / mode, "ppo", BUDGET, seed, mode)
        print(datetime.now(UTC).isoformat(), f"{index}/{len(jobs)}", mode, result, flush=True)


if __name__ == "__main__":
    main()
