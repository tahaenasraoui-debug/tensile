"""
Trains a small network on 1,797 real handwritten digits and reports held-out accuracy.

    python examples/digits.py               # convolutional network
    python examples/digits.py --model mlp   # fully connected network
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from tensile import Tensor, nn, no_grad, optim
from tensile.data import DataLoader, TensorDataset

DATA_PATH = Path(__file__).parent / "data" / "digits.csv.gz"


def load_digits(
    test_size: int = 360, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns x_train, y_train, x_test, y_test. Images are (N, 1, 8, 8), scaled to [0, 1]."""
    table = np.loadtxt(DATA_PATH, delimiter=",")
    order = np.random.default_rng(seed).permutation(len(table))
    images = table[order, :-1].reshape(-1, 1, 8, 8) / 16.0
    labels = table[order, -1].astype(np.int64)
    return images[test_size:], labels[test_size:], images[:test_size], labels[:test_size]


def build_model(kind: str) -> nn.Sequential:
    if kind == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64, 10),
    )  # fmt: skip


def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    with no_grad():
        predictions = model(Tensor(x)).numpy().argmax(axis=-1)
    model.train()
    return float((predictions == y).mean())


def train(kind: str, epochs: int, seed: int, verbose: bool = True) -> float:
    np.random.seed(seed)
    x_train, y_train, x_test, y_test = load_digits()
    model = build_model(kind)
    optimizer = optim.AdamW(model.parameters(), lr=0.01)
    scheduler = optim.CosineAnnealingLR(optimizer, T_max=epochs)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64)

    for epoch in range(1, epochs + 1):
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = nn.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        scheduler.step()
        if verbose:
            print(
                f"epoch {epoch:2d}  train loss {total / len(x_train):.4f}  "
                f"test accuracy {accuracy(model, x_test, y_test):.1%}"
            )
    return accuracy(model, x_test, y_test)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    start = time.perf_counter()
    train(args.model, args.epochs, args.seed)
    print(f"finished in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
