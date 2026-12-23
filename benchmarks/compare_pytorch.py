"""
Trains the same network in Tensile and PyTorch, from the same weights on the same batches of
real digits, and reports how far apart the two runs drift and how long each takes.

    python benchmarks/compare_pytorch.py

PyTorch runs in float64 because Tensile only computes in float64.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tensile import Tensor, nn, optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from digits import load_digits  # noqa: E402


@dataclass
class Result:
    steps: int
    max_loss_gap: float
    max_weight_gap: float
    tensile_accuracy: float
    torch_accuracy: float
    same_predictions: bool
    tensile_ms: float
    torch_ms: float


def build_pair() -> tuple[nn.Sequential, torch.nn.Sequential]:
    ours = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64, 32), nn.LayerNorm(32), nn.Tanh(),
        nn.BatchNorm1d(32), nn.Linear(32, 10),
    )  # fmt: skip
    t = torch.nn
    theirs = t.Sequential(
        t.Conv2d(1, 8, 3, padding=1), t.ReLU(), t.MaxPool2d(2),
        t.Conv2d(8, 16, 3, padding=1), t.GELU(approximate="tanh"), t.MaxPool2d(2),
        t.Flatten(), t.Linear(64, 32), t.LayerNorm(32), t.Tanh(),
        t.BatchNorm1d(32), t.Linear(32, 10),
    ).double()  # fmt: skip
    theirs.load_state_dict(to_torch_state(ours), strict=False)
    return ours, theirs


def to_torch_state(model: nn.Sequential) -> dict[str, torch.Tensor]:
    """Tensile stores Linear weights as (in, out); PyTorch stores (out, in)."""
    linear = {f"{i}.weight" for i, layer in enumerate(model.layers) if isinstance(layer, nn.Linear)}
    return {k: torch.tensor(v.T if k in linear else v) for k, v in model.state_dict().items()}


def compare(epochs: int = 20, seed: int = 0) -> Result:
    np.random.seed(seed)
    x_train, y_train, x_test, y_test = load_digits()
    ours, theirs = build_pair()
    our_opt = optim.AdamW(ours.parameters(), lr=0.003)
    their_opt = torch.optim.AdamW(theirs.parameters(), lr=0.003)

    loss_gap, our_time, their_time, steps = 0.0, 0.0, 0.0, 0
    for _ in range(epochs):
        order = np.random.permutation(len(x_train))
        for start in range(0, len(order), 64):
            batch = order[start : start + 64]
            x, y = x_train[batch], y_train[batch]
            x_torch, y_torch = torch.from_numpy(x), torch.from_numpy(y)

            t0 = time.perf_counter()
            our_opt.zero_grad()
            our_loss = nn.cross_entropy(ours(Tensor(x)), y)
            our_loss.backward()
            our_opt.step()
            t1 = time.perf_counter()
            their_opt.zero_grad()
            their_loss = torch.nn.functional.cross_entropy(theirs(x_torch), y_torch)
            their_loss.backward()
            their_opt.step()
            t2 = time.perf_counter()

            our_time += t1 - t0
            their_time += t2 - t1
            loss_gap = max(loss_gap, abs(our_loss.item() - their_loss.item()))
            steps += 1

    their_state = theirs.state_dict()
    weight_gap = max(
        float((value - their_state[key]).abs().max()) for key, value in to_torch_state(ours).items()
    )
    ours.eval()
    theirs.eval()
    our_pred = ours(Tensor(x_test)).numpy().argmax(-1)
    with torch.no_grad():
        their_pred = theirs(torch.from_numpy(x_test)).numpy().argmax(-1)
    return Result(
        steps=steps,
        max_loss_gap=loss_gap,
        max_weight_gap=weight_gap,
        tensile_accuracy=float((our_pred == y_test).mean()),
        torch_accuracy=float((their_pred == y_test).mean()),
        same_predictions=bool((our_pred == their_pred).all()),
        tensile_ms=our_time / steps * 1000,
        torch_ms=their_time / steps * 1000,
    )


def main() -> None:
    r = compare()
    print(f"training steps                      {r.steps}")
    print(f"largest loss difference, any step   {r.max_loss_gap:.1e}")
    print(f"largest weight difference at end    {r.max_weight_gap:.1e}")
    print(f"test accuracy (Tensile / PyTorch)   {r.tensile_accuracy:.2%} / {r.torch_accuracy:.2%}")
    print(f"identical test predictions          {'yes' if r.same_predictions else 'no'}")
    print(f"ms per step (Tensile / PyTorch)     {r.tensile_ms:.2f} / {r.torch_ms:.2f}")


if __name__ == "__main__":
    main()
