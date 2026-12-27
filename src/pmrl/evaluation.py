"""Compare frozen policies on paired scenarios. All P&L is in simulated dollars."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from pmrl.agents import Model
from pmrl.agents.baselines import Random
from pmrl.env import MarketEnv
from pmrl.spec import FEATURES, Action, MarketConfig, Policy


@dataclass(frozen=True)
class Episode:
    seed: int
    outcome: int
    pnl: float
    reward: float
    penalty: float
    fees: float
    fills: int
    max_drawdown: float
    mean_abs_inventory: float
    final_inventory: int
    settlement_change: float
    actions: tuple[int, ...]


def run_episode(
    env: MarketEnv, policy: Policy, seed: int, *, on_step: Callable[[dict], None] | None = None
) -> Episode:
    """Only the observation reaches the policy. Extra diagnostics go to the callback."""
    if isinstance(policy, Random):
        policy = policy.for_episode(seed)
    state, _ = env.reset(seed=seed)
    high = drawdown = penalty = total_reward = 0.0
    fills = exposure = 0
    counts = [0] * len(Action)
    for step in range(env.config.steps):
        action = Action(policy.act(state))
        counts[action] += 1
        next_state, reward, done, truncated, info = env.step(action.value)
        if truncated or done != (step == env.config.steps - 1):
            raise RuntimeError("unexpected episode length")
        equity = info["equity"]
        high = max(high, equity)
        drawdown = max(drawdown, high - equity)
        fills += info["fills"]
        exposure += abs(info["inventory"])
        total_reward += reward
        penalty += info["penalty"]
        if on_step is not None:
            on_step(
                {
                    "step": step,
                    "observation": dict(zip(FEATURES, map(float, state), strict=True)),
                    "action": action.name.lower(),
                    "reward": reward,
                    **info,
                }
            )
        state = next_state
    if not math.isclose(total_reward + penalty, equity, abs_tol=1e-9):
        raise RuntimeError("reward did not reconcile with terminal cash")
    return Episode(
        seed=seed,
        outcome=info["outcome"],
        pnl=equity,
        reward=total_reward,
        penalty=penalty,
        fees=info["fees"],
        fills=fills,
        max_drawdown=drawdown,
        mean_abs_inventory=exposure / env.config.steps,
        final_inventory=info["inventory"],
        settlement_change=info["inventory"] * (info["outcome"] - info["mid"]),
        actions=tuple(counts),
    )


def evaluate(
    policies: Mapping[str, Policy], config: MarketConfig, seeds: Sequence[int]
) -> dict[str, list[Episode]]:
    """Each seed selects the same external signals, order draws and outcome for all policies."""
    if not policies:
        raise ValueError("specify at least one policy")
    if not len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("use at least one distinct evaluation seed without duplicates")
    if min(seeds) < 0 or max(seeds) >= 2**32:
        raise ValueError("evaluation seeds must be in [0, 2**32)")
    env = MarketEnv(config)
    try:
        results = {}
        for name, policy in policies.items():
            if isinstance(policy, Model) and policy.metadata["seed"] in seeds:
                raise ValueError(f"evaluation includes the training seed for {name}")
            results[name] = [run_episode(env, policy, seed) for seed in seeds]
        return results
    finally:
        env.close()


def paired_delta(
    sample: np.ndarray, reference: np.ndarray, *, resamples: int = 2000, seed: int = 7301
) -> dict:
    """Percentile bootstrap of paired episode differences, conditional on the fitted policies."""
    a = np.asarray(sample, dtype=float)
    b = np.asarray(reference, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not a.size or resamples < 1:
        raise ValueError(
            "expected matching nonempty one-dimensional samples and positive resamples"
        )
    difference = a - b
    if not np.isfinite(difference).all():
        raise ValueError("samples must be finite")
    delta = float(difference.mean())
    if a.size == 1:
        return {"mean": delta, "ci95": None}
    if np.ptp(difference) == 0:
        return {"mean": delta, "ci95": [delta, delta]}
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    # Batch draws to avoid a resamples x episodes array for large experiments.
    batch = max(1, 250_000 // len(a))
    for start in range(0, resamples, batch):
        block = means[start : start + batch]
        indices = rng.integers(len(a), size=(len(block), len(a)))
        block[:] = difference[indices].mean(axis=1)
    return {"mean": delta, "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def summarize(episodes: Sequence[Episode]) -> dict:
    if not episodes:
        raise ValueError("no episodes to summarize")
    pnl = np.array([e.pnl for e in episodes])
    counts = np.sum([e.actions for e in episodes], axis=0)
    return {
        "episodes": len(episodes),
        "mean_pnl": float(pnl.mean()),
        "pnl_sd": float(pnl.std(ddof=1)) if len(pnl) > 1 else None,
        "worst_5pct_mean_pnl": float(np.sort(pnl)[: math.ceil(len(pnl) * 0.05)].mean()),
        "loss_rate": float((pnl < -1e-10).mean()),
        "mean_reward": float(np.mean([e.reward for e in episodes])),
        "mean_penalty": float(np.mean([e.penalty for e in episodes])),
        "mean_fees": float(np.mean([e.fees for e in episodes])),
        "mean_fills": float(np.mean([e.fills for e in episodes])),
        "mean_max_drawdown": float(np.mean([e.max_drawdown for e in episodes])),
        "mean_abs_inventory": float(np.mean([e.mean_abs_inventory for e in episodes])),
        "mean_abs_final_inventory": float(np.mean([abs(e.final_inventory) for e in episodes])),
        "mean_settlement_change": float(np.mean([e.settlement_change for e in episodes])),
        "action_fraction": {a.name.lower(): float(counts[a] / counts.sum()) for a in Action},
    }


def report(results: Mapping[str, list[Episode]], reference: str = "fixed") -> dict:
    """Refuse to compare differently ordered or unpaired episodes."""
    if reference not in results:
        raise ValueError(f"missing reference policy {reference!r}")
    base = results[reference]
    pairs = [(e.seed, e.outcome) for e in base]
    if len({e.seed for e in base}) != len(base):
        raise ValueError("episode seeds must be unique")
    rows = {}
    for name, episodes in results.items():
        if [(e.seed, e.outcome) for e in episodes] != pairs:
            raise ValueError("episodes are not paired by seed and outcome")
        row = summarize(episodes)
        for key in ("pnl", "reward"):
            row[f"delta_{key}"] = paired_delta(
                np.array([getattr(e, key) for e in episodes]),
                np.array([getattr(e, key) for e in base]),
            )
        rows[name] = row
    return {"reference": reference, "policies": rows}


def episode_rows(results: Mapping[str, list[Episode]]):
    """Long-format output suitable for CSV or JSON Lines."""
    for name, episodes in results.items():
        for episode in episodes:
            row = asdict(episode)
            counts = row.pop("actions")
            yield {"policy": name, **row, **{f"n_{a.name.lower()}": counts[a] for a in Action}}
