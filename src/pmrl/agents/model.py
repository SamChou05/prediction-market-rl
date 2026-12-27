"""Portable, inference-only policies. Checkpoints contain numbers and JSON metadata."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import NDArray

from pmrl.spec import FEATURES, Action, MarketConfig, Observation

from . import deep, tabular

FORMAT_VERSION = 1
MAX_BYTES = 1_000_000
ALGORITHMS = ("q", "dqn", "ppo")


def validate_run(algorithm: str, steps: int, seed: int) -> None:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algorithm!r}. Choose q, dqn or ppo.")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")


def _validate(metadata: dict, weights: dict[str, NDArray]) -> None:
    if type(metadata["format_version"]) is not int or metadata["format_version"] != FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint version")
    if metadata["features"] != list(FEATURES) or metadata["actions"] != [a.name for a in Action]:
        raise ValueError("Incompatible observation or action order")
    if metadata.get("reward_mode", "binary") not in ("binary", "posterior", "innovation"):
        raise ValueError("Unknown training reward mode")
    algorithm = metadata["algorithm"]
    validate_run(algorithm, metadata["requested_steps"], metadata["seed"])
    actual = metadata["actual_steps"]
    if type(actual) is not int or actual < metadata["requested_steps"]:
        raise ValueError("Invalid training step count")
    if set(metadata["config"]) != set(MarketConfig.__dataclass_fields__):
        raise ValueError("Incompatible market configuration")
    MarketConfig(**metadata["config"])
    parameters = metadata["hyperparameters"]
    if not isinstance(parameters, dict) or not isinstance(metadata["versions"], dict):
        raise ValueError("Invalid training metadata")
    if algorithm == "q":
        if parameters.get("cuts") != [list(cuts) for cuts in tabular.CUTS]:
            raise ValueError("Incompatible Q-learning bins")
        shapes = {"table": tabular.TABLE_SHAPE}
    else:
        identifying_key = "train_freq" if algorithm == "dqn" else "n_steps"
        if identifying_key not in parameters or parameters.get("policy_kwargs") != {
            "net_arch": [deep.HIDDEN, deep.HIDDEN],
        }:
            raise ValueError("Incompatible policy architecture or algorithm")
        shapes = deep.SHAPES
    if weights.keys() != shapes.keys():
        raise ValueError("Unexpected model parameters")
    for key, values in weights.items():
        if values.shape != shapes[key] or not np.isfinite(values).all():
            raise ValueError(f"Expected finite {key} of shape {shapes[key]}")


@dataclass
class Model:
    """An inference policy for evaluation, replay or paper trading."""

    metadata: dict
    weights: dict[str, NDArray]

    def scores(self, observation: Observation) -> NDArray:
        """Return Q-values for q/dqn or unnormalized action logits for ppo."""
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (len(FEATURES),) or not np.isfinite(observation).all():
            raise ValueError("Expected a finite observation in FEATURES order")
        algorithm = self.metadata["algorithm"]
        if algorithm == "q":
            return self.weights["table"][tabular.discretize(observation)].copy()
        scores = deep.forward(observation, self.weights, algorithm)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite neural policy scores")
        return scores

    def act(self, observation: Observation) -> int:
        """Greedy action. Ties go to the lowest index, so unseen table rows idle."""
        return int(self.scores(observation).argmax())

    def save(self, path: Path | str) -> None:
        """Write a complete checkpoint before replacing any previous version."""
        _validate(self.metadata, self.weights)
        data = {
            "metadata": self.metadata,
            "weights": {key: array.tolist() for key, array in self.weights.items()},
        }
        encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        if len(encoded) > MAX_BYTES:
            raise ValueError("Checkpoint exceeds size limit")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, delete_on_close=False) as temp:
            temp.write(encoded)
            temp.close()
            Path(temp.name).replace(destination)


def load(path: Path | str) -> Model:
    """Validate the JSON schema and array dimensions before exposing a policy."""
    with Path(path).open("rb") as stream:
        encoded = stream.read(MAX_BYTES + 1)
    if len(encoded) > MAX_BYTES:
        raise ValueError("Checkpoint exceeds size limit")
    try:
        data = json.loads(encoded)
        if not isinstance(data, dict) or set(data) != {"metadata", "weights"}:
            raise ValueError("Expected model metadata and weights")
        metadata = data["metadata"]
        if not isinstance(metadata, dict) or not isinstance(data["weights"], dict):
            raise ValueError("Malformed model metadata or weights")
        dtype = np.float64 if metadata["algorithm"] == "q" else np.float32
        weights = {}
        for key, rows in data["weights"].items():
            values = np.asarray(rows)
            if values.dtype.kind not in "iuf":
                raise ValueError("Weights must be numeric")
            with np.errstate(over="ignore"):
                weights[key] = values.astype(dtype, copy=False)
        # The JSON decoder also accepts NaN and Infinity. Reject those in metadata.
        json.dumps(metadata, allow_nan=False)
        _validate(metadata, weights)
    except (ValueError, TypeError, OverflowError, RecursionError, KeyError) as exc:
        raise ValueError(f"Invalid model checkpoint: {exc}") from exc
    return Model(metadata, weights)
