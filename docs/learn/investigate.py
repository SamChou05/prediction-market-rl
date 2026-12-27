"""Compare two Q-learning budgets on simulated markets. See investigate.md."""

import argparse

from pmrl.agents import baseline, train
from pmrl.evaluation import evaluate, report
from pmrl.spec import MarketConfig

CONFIG = MarketConfig(steps=32, fee=0.001)
TRAIN_SEED = 73
VALIDATION = range(731_000, 731_128)
TEST = range(732_000, 732_512)


def compare(policies, seeds):
    episodes = evaluate(policies, CONFIG, seeds)
    rows = report(episodes, reference="inventory")["policies"]
    print(f"{'policy':>10}   reward      P&L   penalty   fills   avg |shares|")
    for name, row in rows.items():
        print(
            f"{name:>10} {row['mean_reward']:+8.4f} {row['mean_pnl']:+8.4f}"
            f" {row['mean_penalty']:9.4f} {row['mean_fills']:7.2f}"
            f" {row['mean_abs_inventory']:14.2f}"
        )
    return rows


def main(test):
    controls = {"idle": baseline("idle"), "inventory": baseline("inventory")}
    candidates = {
        f"q-{steps}": train("q", CONFIG, steps, seed=TRAIN_SEED) for steps in (2_048, 8_192)
    }

    print("Validation means per episode (money in simulated dollars)")
    rows = compare(controls | candidates, VALIDATION)
    # max keeps the first candidate on an exact tie, so the shorter run wins.
    pick = max(candidates, key=lambda name: rows[name]["mean_reward"])
    print(f"Selected {pick} by mean validation reward")
    if not test:
        return

    print("\nTest means per episode (money in simulated dollars)")
    rows = compare(controls | {pick: candidates[pick]}, TEST)
    delta = rows[pick]["delta_reward"]
    low, high = delta["ci95"]
    print(f"{pick} minus inventory, mean paired reward difference {delta['mean']:+.4f}")
    print(f"Paired 95% bootstrap interval [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also evaluate the frozen choice")
    main(parser.parse_args().test)
