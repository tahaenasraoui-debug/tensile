# tensile/nn/losses.py
"""
Numerically stable loss functions and Modules for Tensile.
"""

from __future__ import annotations

import numpy as np

from tensile.nn.module import Module
from tensile.tensor import Tensor


def mse_loss(pred: Tensor, target: Tensor | np.ndarray) -> Tensor:
    """Mean squared error: mean((pred - target)^2)."""
    target_t = target if isinstance(target, Tensor) else Tensor(target)
    if pred.shape != target_t.shape:
        # Broadcasting (N, 1) against (N,) would average N^2 unrelated differences.
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target_t.shape}.")
    return ((pred - target_t) ** 2).mean()


def _target_distribution(target: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Turns class indices (N,) into one-hot rows (N, C); probability targets pass through."""
    n_samples, num_classes = shape
    if target.shape == shape:
        return target.astype(np.float64)
    if target.shape != (n_samples,):
        raise ValueError(f"Incompatible target shape {target.shape} for logits shape {shape}.")
    indices = target.astype(np.int64)
    if np.any(indices != target):
        raise ValueError("Class indices must be integers.")
    if indices.size and (indices.min() < 0 or indices.max() >= num_classes):
        # NumPy would read a label of -1 as the last class.
        raise ValueError(f"Class indices must be in [0, {num_classes}).")
    one_hot = np.zeros(shape)
    one_hot[np.arange(n_samples), indices] = 1.0
    return one_hot


def cross_entropy(logits: Tensor, target: Tensor | np.ndarray) -> Tensor:
    """
    Cross-entropy between logits (N, C) and either class indices (N,) or probabilities (N, C),
    averaged over the batch. A single sample may drop the batch axis.

    Works on log-probabilities computed with the log-sum-exp trick, so large logits do not
    overflow. The gradient with respect to the logits is (softmax(logits) - target) / N.
    """
    target_arr = target.data if isinstance(target, Tensor) else np.asarray(target)
    z = np.atleast_2d(logits.data)
    if logits.ndim == 1:
        target_arr = target_arr[np.newaxis]
    y = _target_distribution(target_arr, z.shape)

    shifted = z - z.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    # Skip classes with zero target: 0 * -inf would be nan.
    loss = -np.where(y == 0, 0.0, y * log_probs).sum() / len(z)

    def backward(g: np.ndarray) -> None:
        # Probability targets need not sum to 1, hence the row sum.
        grad = (np.exp(log_probs) * y.sum(axis=-1, keepdims=True) - y) / len(z)
        logits._accumulate(g * grad.reshape(logits.shape))

    return Tensor._from_op(np.asarray(loss), (logits,), "CrossEntropyLoss", backward, name="Loss")


class CrossEntropyLoss(Module):
    """Module wrapper for numerically stable CrossEntropyLoss."""

    def forward(self, logits: Tensor, target: Tensor | np.ndarray) -> Tensor:
        return cross_entropy(logits, target)

    def __repr__(self) -> str:
        return "CrossEntropyLoss()"


class MSELoss(Module):
    """Module wrapper for Mean Squared Error Loss."""

    def forward(self, pred: Tensor, target: Tensor | np.ndarray) -> Tensor:
        return mse_loss(pred, target)

    def __repr__(self) -> str:
        return "MSELoss()"
