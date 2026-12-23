"""
Parameter optimization algorithms (SGD with Momentum, Adam, AdamW, and RMSprop).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from tensile.tensor import Tensor


class Optimizer:
    """Base class for all optimizers."""

    def __init__(self, params: Iterable[Tensor], lr: float = 1e-3) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        self.params: list[Tensor] = list(params)
        if not self.params:
            raise ValueError("Optimizer got no parameters to update.")
        self.lr: float = float(lr)

    def zero_grad(self) -> None:
        """Clears the gradients of all optimized Tensor parameters."""
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        """Performs a single optimization step."""
        raise NotImplementedError("Optimizer subclasses must implement step().")


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr=lr)
        self.momentum: float = float(momentum)
        self.weight_decay: float = float(weight_decay)
        self.velocities: list[np.ndarray] = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for p, velocity in zip(self.params, self.velocities, strict=True):
            if p.grad is None:
                continue
            update = p.grad
            if self.weight_decay != 0.0:
                update = update + self.weight_decay * p.data
            if self.momentum > 0.0:
                velocity *= self.momentum
                velocity += update
                update = velocity
            p.data -= self.lr * update


class Adam(Optimizer):
    """Adam (Kingma & Ba, 2014). Weight decay is added to the gradient, as in PyTorch."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr=lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps: float = float(eps)
        self.weight_decay: float = float(weight_decay)
        self.t: int = 0
        self.m: list[np.ndarray] = [np.zeros_like(p.data) for p in self.params]
        self.v: list[np.ndarray] = [np.zeros_like(p.data) for p in self.params]

    def _decayed_grad(self, p: Tensor) -> np.ndarray:
        return p.grad if self.weight_decay == 0.0 else p.grad + self.weight_decay * p.data

    def step(self) -> None:
        self.t += 1
        correction1 = 1.0 - self.beta1 ** self.t
        correction2 = 1.0 - self.beta2 ** self.t

        for p, m, v in zip(self.params, self.m, self.v, strict=True):
            if p.grad is None:
                continue
            g = self._decayed_grad(p)
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g ** 2
            p.data -= self.lr * (m / correction1) / (np.sqrt(v / correction2) + self.eps)


class AdamW(Adam):
    """Adam with weight decay applied to the weights directly (Loshchilov & Hutter, 2017)."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    def _decayed_grad(self, p: Tensor) -> np.ndarray:
        p.data *= 1.0 - self.lr * self.weight_decay
        return p.grad


class RMSprop(Optimizer):
    """
    RMSprop optimizer maintaining moving average of squared gradients.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
    ) -> None:
        super().__init__(params, lr=lr)
        self.alpha: float = float(alpha)
        self.eps: float = float(eps)
        self.weight_decay: float = float(weight_decay)
        self.momentum: float = float(momentum)

        self.square_avg: list[np.ndarray] = [np.zeros_like(p.data) for p in self.params]
        self.momentum_buffer: list[np.ndarray] = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for p, avg, buf in zip(self.params, self.square_avg, self.momentum_buffer, strict=True):
            if p.grad is None:
                continue
            g = p.grad if self.weight_decay == 0.0 else p.grad + self.weight_decay * p.data
            avg *= self.alpha
            avg += (1.0 - self.alpha) * g ** 2
            update = g / (np.sqrt(avg) + self.eps)
            if self.momentum > 0.0:
                buf *= self.momentum
                buf += update
                update = buf
            p.data -= self.lr * update
