"""
Serves the graph inspector with a live network behind it, trained by the Python engine.

    uvicorn visualizer.server:app

There is one network per server, shared by every open page. This is a local tool: it has no
authentication, so do not expose it to a network.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tensile import Tensor, nn, no_grad, optim

WEB_DIR = Path(__file__).resolve().parent / "web"
GRID_SIZE = 48
GRID_LIMIT = 2.0

Dataset = Literal["moons", "circles", "xor", "spiral"]
Activation = Literal["tanh", "relu", "leaky_relu", "gelu", "sigmoid"]
OptimizerName = Literal["adam", "adamw", "rmsprop", "sgd"]

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
}


def make_dataset(kind: Dataset, n_samples: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Returns points (N, 2) within [-2, 2] and labels (N,) of 0 or 1."""
    rng = np.random.default_rng(seed)
    y = np.arange(n_samples) % 2
    side = 2 * y - 1

    if kind == "xor":
        points = rng.uniform(-1.4, 1.4, size=(n_samples, 2))
        return points, (points[:, 0] * points[:, 1] < 0).astype(np.int64)
    if kind == "circles":
        angle = rng.uniform(0, 2 * np.pi, n_samples)
        radius = np.where(y == 1, 1.3, 0.5)
        points = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    elif kind == "spiral":
        t = rng.uniform(0.1, 1.0, n_samples)
        angle = t * 2.5 * np.pi
        points = 1.5 * (t * side * np.stack([np.cos(angle), np.sin(angle)])).T
    else:
        angle = rng.uniform(0, np.pi, n_samples)
        x1 = np.where(y == 1, 1 - np.cos(angle), np.cos(angle)) - 0.5
        x2 = np.where(y == 1, 0.5 - np.sin(angle), np.sin(angle)) - 0.25
        points = np.stack([x1, x2], axis=1)
    noise = 0.05 if kind == "spiral" else 0.1
    return points + rng.normal(0.0, noise, size=points.shape), y.astype(np.int64)


class Config(BaseModel):
    dataset: Dataset = "moons"
    activation: Activation = "tanh"
    hidden: int = Field(default=16, ge=2, le=64)
    optimizer: OptimizerName = "adam"


class StepRequest(Config):
    lr: float = Field(default=0.03, gt=0.0, le=1.0)
    steps: int = Field(default=1, ge=0, le=50)
    reset: bool = False


class Session:
    """The network being trained, along with the graph of its latest loss."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.steps = 0
        np.random.seed(0)
        self.x, self.y = make_dataset(config.dataset)
        activation = ACTIVATIONS[config.activation]
        self.model = nn.Sequential(
            nn.Linear(2, config.hidden, name_prefix="layer1"),
            activation(),
            nn.Linear(config.hidden, config.hidden, name_prefix="layer2"),
            activation(),
            nn.Linear(config.hidden, 2, name_prefix="layer3"),
        )
        params = self.model.parameters()
        self.optimizer: optim.Optimizer = {
            "adam": optim.Adam,
            "adamw": optim.AdamW,
            "rmsprop": optim.RMSprop,
            "sgd": lambda p: optim.SGD(p, momentum=0.9),
        }[config.optimizer](params)
        self._forward_backward()

    def _forward_backward(self) -> None:
        self.optimizer.zero_grad()
        logits = self.model(Tensor(self.x, name="points"))
        logits.name = "logits"
        loss = nn.cross_entropy(logits, self.y)
        loss.backward()
        self.loss = loss.item()
        self.accuracy = float((logits.numpy().argmax(axis=-1) == self.y).mean())
        self.graph = loss.to_graph_dict()

    def step(self, count: int, lr: float) -> None:
        self.optimizer.lr = lr
        for _ in range(count):
            # Gradients are already in place from the previous pass. Recomputing them after the
            # update keeps the reported loss and graph in line with the current weights.
            self.optimizer.step()
            self._forward_backward()
            self.steps += 1

    def snapshot(self) -> dict[str, Any]:
        axis = np.linspace(-GRID_LIMIT, GRID_LIMIT, GRID_SIZE)
        grid = np.stack(np.meshgrid(axis, axis[::-1]), axis=-1).reshape(-1, 2)  # top row first
        with no_grad():
            probs = nn.Softmax()(self.model(Tensor(grid))).numpy()[:, 1]
        return {
            "config": self.config.model_dump(),
            "steps": self.steps,
            "loss": self.loss,
            "accuracy": self.accuracy,
            "points": self.x.tolist(),
            "labels": self.y.tolist(),
            "surface": {"size": GRID_SIZE, "limit": GRID_LIMIT, "probs": probs.round(4).tolist()},
            "graph": self.graph,
        }


app = FastAPI(title="Tensile graph inspector")
_session = Session(Config())
_lock = threading.Lock()  # FastAPI runs these handlers in a thread pool


@app.post("/api/step")
def step(request: StepRequest) -> dict[str, Any]:
    """Trains for `steps` steps, starting over first if the configuration changed."""
    global _session
    config = Config(**request.model_dump(include=set(Config.model_fields)))
    with _lock:
        if request.reset or config != _session.config:
            _session = Session(config)
        _session.step(request.steps, request.lr)
        if not np.isfinite(_session.loss):  # JSON has no way to write nan
            raise HTTPException(409, "Training diverged. Lower the learning rate and reset.")
        return _session.snapshot()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    return page.replace('data-live="false"', 'data-live="true"')


# Mounted last so the routes above win. The page loads its files by relative path, which works
# the same here, on GitHub Pages and straight from disk.
app.mount("/", StaticFiles(directory=WEB_DIR), name="web")
