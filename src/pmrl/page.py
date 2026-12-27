"""Export one self-contained, network-free decision walkthrough."""

import json
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path

from pmrl.agents import Model
from pmrl.inspector import build_episode
from pmrl.spec import MarketConfig


def export_episode(
    path: Path,
    config: MarketConfig,
    seed: int,
    model: Model | None = None,
    *,
    models: Mapping[str, Model] | None = None,
):
    data = build_episode(config, seed, model, models=models)
    template = files("pmrl").joinpath("episode.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(template.replace("__PMRL_DATA__", encoded))
