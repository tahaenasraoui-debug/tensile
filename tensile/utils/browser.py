"""
Loads networks exported from the browser playground ("Export weights").
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tensile import nn
from tensile.tensor import Tensor

_FEATURES: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "x1": lambda x, y: x,
    "x2": lambda x, y: y,
    "x1_sq": lambda x, y: x * x,
    "x2_sq": lambda x, y: y * y,
    "x1_x2": lambda x, y: x * y,
    "sin_x1": lambda x, y: np.sin(np.pi * x),
    "sin_x2": lambda x, y: np.sin(np.pi * y),
}

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "sigmoid": nn.Sigmoid,
}


class PlaneFeatures(nn.Module):
    """Turns points (N, 2) into the input features chosen in the playground."""

    def __init__(self, names: list[str]) -> None:
        super().__init__()
        self.names = list(names)

    def forward(self, points: Tensor) -> Tensor:
        x, y = points.data[:, 0], points.data[:, 1]
        return Tensor(np.stack([_FEATURES[name](x, y) for name in self.names], axis=1))

    def __repr__(self) -> str:
        return f"PlaneFeatures({self.names})"


def load_browser_model(source: str | Path | dict[str, Any]) -> nn.Sequential:
    """
    Rebuilds a playground network from its exported JSON file (or the parsed dictionary).
    The model maps points (N, 2) to the probability of class B, shaped (N, 1).
    """
    spec = source if isinstance(source, dict) else json.loads(Path(source).read_text())
    if spec.get("format") != "tensile-playground" or spec.get("version") != 1:
        raise ValueError("Not a playground export this version of Tensile can read.")

    layers: list[nn.Module] = [PlaneFeatures(spec["features"])]
    last = len(spec["weights"]) - 1
    for i, (weight, bias) in enumerate(zip(spec["weights"], spec["biases"], strict=True)):
        linear = nn.Linear(spec["sizes"][i], spec["sizes"][i + 1])
        # The playground stores one row per output neuron; Linear stores one per input.
        linear.load_state_dict({"weight": np.array(weight).T, "bias": np.array(bias)})
        layers += [linear, nn.Sigmoid() if i == last else _ACTIVATIONS[spec["activation"]]()]
    return nn.Sequential(layers)
