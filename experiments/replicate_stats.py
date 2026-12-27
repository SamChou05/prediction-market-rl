"""Aggregate a balanced panel of frozen PPO fits and paired evaluation scenarios."""

from collections.abc import Mapping, Sequence
from math import isfinite

import numpy as np

from pmrl.evaluation import Episode, summarize
from pmrl.spec import Action

if __package__:
    from .replicate_fit import MODES, SEEDS
else:  # Direct execution of the scoring script.
    from replicate_fit import MODES, SEEDS

BOOTSTRAP = {"resamples": 2_000, "seed": 8441}
_CONTRASTS = (
    ("innovation", "inventory"),
    ("innovation", "binary"),
    ("binary", "inventory"),
)
_METRICS = ("reward", "pnl")
_MAX_DRAW_ENTRIES = 250_000


def _check_panel(results: Mapping[str, Sequence[Episode]], scenarios: Sequence[int]) -> None:
    expected = {"idle", "inventory"} | {f"{mode}-{seed}" for mode in MODES for seed in SEEDS}
    if set(results) != expected:
        raise ValueError(
            f"Missing policies {sorted(expected - set(results))}, "
            f"unexpected policies {sorted(set(results) - expected)}"
        )
    if not len(scenarios) or len(set(scenarios)) != len(scenarios):
        raise ValueError("Expected a nonempty sequence of unique scenarios")
    outcomes = [episode.outcome for episode in results["idle"]]
    if len(outcomes) != len(scenarios) or not set(outcomes) <= {0, 1}:
        raise ValueError("Expected one binary outcome per scenario")
    pairs = list(zip(scenarios, outcomes, strict=True))
    for name, run in results.items():
        if [(e.seed, e.outcome) for e in run] != pairs:
            raise ValueError(f"Unpaired or missing scenario in {name}")
        for e in run:
            measures = (
                e.reward,
                e.pnl,
                e.penalty,
                e.fees,
                e.fills,
                e.max_drawdown,
                e.mean_abs_inventory,
                e.final_inventory,
                e.settlement_change,
                *e.actions,
            )
            if not all(map(isfinite, measures)):
                raise ValueError(f"Nonfinite episode results for {name}")
            if len(e.actions) != len(Action) or min(e.actions) < 0 or not sum(e.actions):
                raise ValueError(f"Invalid action counts for {name}")


def _draw_counts(rng: np.random.Generator, rows: int, n: int) -> np.ndarray:
    """A row records the multiplicity of every index in n draws with replacement."""
    indices = rng.integers(n, size=(rows, n))
    return np.array([np.bincount(row, minlength=n) for row in indices], dtype=float)


def _bootstrap(differences: np.ndarray, *, seed: int, resamples: int):
    """Paired percentile intervals for [market, fit, contrast, metric] differences."""
    markets, fits, contrasts, metrics = differences.shape
    rng = np.random.default_rng(seed)
    # Draw markets first, sharing each resample across fits, policies and outcomes.
    # Store one mean per fit and endpoint, never a replicated market × fit panel.
    values = differences.reshape(markets, -1)
    by_fit = np.empty((resamples, fits, contrasts, metrics))
    batch = max(1, _MAX_DRAW_ENTRIES // markets)
    for start in range(0, resamples, batch):
        block = by_fit[start : start + batch]
        counts = _draw_counts(rng, len(block), markets)
        block[:] = (counts @ values / markets).reshape(block.shape)

    conditional = by_fit.mean(axis=1)
    # The independent fit draw weights the SAME sampled markets for each fit.
    # This is the Cartesian product of the two resampled sets of indices.
    fit_counts = _draw_counts(rng, resamples, fits)
    joint = np.einsum("rf,rfcm->rcm", fit_counts, by_fit) / fits
    return (
        np.quantile(conditional, [0.025, 0.975], axis=0),
        np.quantile(joint, [0.025, 0.975], axis=0),
    )


def _values(runs: Sequence[Sequence[Episode]]) -> np.ndarray:
    """A market by fit by endpoint array. A single control broadcasts over fits."""
    return np.stack(
        [np.array([(e.reward, e.pnl) for e in run], dtype=float) for run in runs],
        axis=1,
    )


def aggregate(results: Mapping[str, Sequence[Episode]], scenarios: Sequence[int]) -> dict:
    """Summarize individual episode risk and estimate paired mean differences."""
    _check_panel(results, scenarios)
    policies = {name: summarize(results[name]) for name in ("idle", "inventory")}
    values = {"inventory": _values([results["inventory"]])}
    for mode in MODES:
        runs = [results[f"{mode}-{seed}"] for seed in SEEDS]
        # Pool the episode rows for the tail of a randomly chosen fit. Averaging
        # across policies first would conceal losses from individual positions.
        policies[mode] = summarize([episode for run in runs for episode in run])
        policies[mode]["fits"] = {
            str(seed): summarize(run) for seed, run in zip(SEEDS, runs, strict=True)
        }
        values[mode] = _values(runs)

    panel = np.stack([values[a] - values[b] for a, b in _CONTRASTS], axis=2)
    conditional, joint = _bootstrap(panel, **BOOTSTRAP)
    fit_means = panel.mean(axis=0)
    contrasts = {}
    for i, (a, b) in enumerate(_CONTRASTS):
        rows = {}
        for j, metric in enumerate(_METRICS):
            per_fit = fit_means[:, i, j]
            rows[metric] = {
                "mean": float(per_fit.mean()),
                "scenario_ci95": conditional[:, i, j].tolist(),
                "joint_ci95": joint[:, i, j].tolist(),
                "by_seed": {str(s): float(v) for s, v in zip(SEEDS, per_fit, strict=True)},
            }
        contrasts[f"{a}-{b}"] = rows

    return {
        "scenarios": len(scenarios),
        "training_seeds": list(SEEDS),
        "bootstrap": dict(BOOTSTRAP),
        "policies": policies,
        "contrasts": contrasts,
    }
