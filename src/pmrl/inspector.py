"""Build an offline comparison of policies on one common simulated episode."""

import re
from collections.abc import Mapping
from dataclasses import asdict

import numpy as np

from pmrl.agents import Model, baseline
from pmrl.env import MarketEnv
from pmrl.evaluation import run_episode
from pmrl.spec import FEATURES, Action, MarketConfig, Policy


def _scalars(row: dict) -> dict:
    """MarketConfig can contain NumPy scalars. Give the browser native JSON numbers."""
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}


def _trace(env: MarketEnv, policy: Policy, seed: int) -> dict:
    steps = []
    score_kind = None
    if isinstance(policy, Model):
        score_kind = "logits" if policy.metadata["algorithm"] == "ppo" else "q"

    def record(row: dict) -> None:
        before = steps[-1]["inventory"] if steps else 0
        scores = None
        if isinstance(policy, Model):
            state = np.array([row["observation"][key] for key in FEATURES], dtype=np.float32)
            scores = policy.scores(state).tolist()

        prior_reward = steps[-1]["cumulative_reward"] if steps else 0.0
        prior_penalty = steps[-1]["cumulative_penalty"] if steps else 0.0
        row.update(
            inventory_before=before,
            scores=scores,
            cumulative_reward=prior_reward + row["reward"],
            cumulative_penalty=prior_penalty + row["penalty"],
            settlement_change=0.0,
            outcome=row.get("outcome"),
        )
        steps.append(_scalars(row))

    episode = run_episode(env, policy, seed, on_step=record)
    summary = _scalars(asdict(episode))
    summary["actions"] = list(episode.actions)
    steps[-1]["settlement_change"] = summary["settlement_change"]
    return {"score_kind": score_kind, "summary": summary, "steps": steps}


def build_episode(
    config: MarketConfig,
    seed: int,
    model: Model | None = None,
    *,
    models: Mapping[str, Model] | None = None,
) -> dict:
    """Run the three rules and frozen policies on the same held-out seed.

    The single-model API retains the algorithm as the key. The models mapping
    uses explicit labels so separate fits of the same algorithm stay distinct.

    Each step's observation, book, maker quotes and scores precede execution.
    Inventory is recorded after fills and immediately before any settlement.
    Equity includes settlement on the last step. Only that row reveals the outcome.
    The top-level outcome and policy summaries describe the completed episode.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if model is not None and models is not None:
        raise ValueError("pass either model or models")
    policies = {name: baseline(name) for name in ("idle", "fixed", "inventory")}
    learned = {model.metadata["algorithm"]: model} if model is not None else models or {}
    reserved = {*policies, "random", "constructor", "prototype"}
    for name, fitted in learned.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(
                "model names must begin with a letter or digit and use only ASCII letters, "
                "digits, dots, underscores and hyphens"
            )
        if name.lower() in reserved:
            raise ValueError("choose distinct model names that do not conflict with reserved names")
        reserved.add(name.lower())
        if seed == fitted.metadata["seed"]:
            raise ValueError("choose an episode seed different from the training seed")
        policies[name] = fitted

    with MarketEnv(config) as env:
        traces = {name: _trace(env, policy, seed) for name, policy in policies.items()}
    data = {
        "seed": seed,
        "config": _scalars(asdict(config)),
        "actions": [action.name.lower() for action in Action],
        "outcome": traces["idle"]["summary"]["outcome"],
        "policies": traces,
    }
    if models:
        # JavaScript reorders numeric object keys. Keep the caller's explicit order.
        data["policy_order"] = list(policies)
        for name, fitted in models.items():
            metadata = fitted.metadata
            traces[name]["training"] = {
                "algorithm": metadata["algorithm"],
                "reward_mode": metadata.get("reward_mode", "binary"),
                "seed": metadata["seed"],
                "steps": metadata.get("actual_steps"),
            }
    return data
