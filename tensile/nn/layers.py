# tensile/nn/layers.py
"""
Neural network layers, activations, convolutional modules, and sequential containers for Tensile.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tensile.nn.module import Module
from tensile.tensor import Tensor, unbroadcast


class Linear(Module):
    """
    Affine transformation: y = x @ W + b.

    `weight` has shape (in_features, out_features), the transpose of PyTorch's layout.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        name_prefix: str = "",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        scale = np.sqrt(2.0 / in_features)
        weight_data = np.random.randn(in_features, out_features) * scale
        prefix = f"{name_prefix}." if name_prefix else ""
        self.weight = Tensor(weight_data, requires_grad=True, name=f"{prefix}weight")

        if bias:
            self.bias: Tensor | None = Tensor(
                np.zeros((out_features,), dtype=np.float64),
                requires_grad=True,
                name=f"{prefix}bias",
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.bias is not None})"
        )


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self) -> str:
        return "ReLU()"


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = float(negative_slope)

    def forward(self, x: Tensor) -> Tensor:
        slopes = np.where(x.data > 0, 1.0, self.negative_slope)

        def backward(g: np.ndarray) -> None:
            x._accumulate(g * slopes)

        return Tensor._from_op(x.data * slopes, (x,), "LeakyReLU", backward)

    def __repr__(self) -> str:
        return f"LeakyReLU(negative_slope={self.negative_slope})"


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

    def __repr__(self) -> str:
        return "Sigmoid()"


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()

    def __repr__(self) -> str:
        return "Tanh()"


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.gelu()

    def __repr__(self) -> str:
        return "GELU()"


class Dropout(Module):
    """
    Randomly zeroes some elements of the input tensor with probability `p`
    using samples from a Bernoulli distribution during training.
    """

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if p < 0.0 or p >= 1.0:
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x

        keep_p = 1.0 - self.p
        mask = (np.random.rand(*x.shape) < keep_p) / keep_p

        def backward(g: np.ndarray) -> None:
            x._accumulate(g * mask)

        return Tensor._from_op(x.data * mask, (x,), "Dropout", backward)

    def __repr__(self) -> str:
        return f"Dropout(p={self.p})"


def _normalize(
    x: Tensor,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float,
    weight: Tensor | None,
    bias: Tensor | None,
    affine_shape: tuple[int, ...],
    stats_axes: tuple[int, ...] | None,
    op: str,
) -> Tensor:
    """
    Computes `(x - mean) / sqrt(var + eps) * weight + bias` as one graph node.

    `stats_axes` lists the axes `mean` and `var` were computed over, so their dependence on
    `x` is differentiated too. Pass None when they are constants (BatchNorm in eval mode).
    """
    std_inv = 1.0 / np.sqrt(var + eps)
    x_hat = (x.data - mean) * std_inv
    out_data = x_hat
    if weight is not None:
        out_data = out_data * weight.data.reshape(affine_shape)
    if bias is not None:
        out_data = out_data + bias.data.reshape(affine_shape)

    def backward(g: np.ndarray) -> None:
        if bias is not None:
            bias._accumulate(unbroadcast(g, affine_shape).reshape(bias.shape))
        if weight is not None:
            weight._accumulate(unbroadcast(g * x_hat, affine_shape).reshape(weight.shape))
            g = g * weight.data.reshape(affine_shape)
        if x.requires_grad:
            if stats_axes is not None:
                g = (
                    g
                    - g.mean(axis=stats_axes, keepdims=True)
                    - x_hat * (g * x_hat).mean(axis=stats_axes, keepdims=True)
                )
            x._accumulate(g * std_inv)

    parents = [t for t in (x, weight, bias) if t is not None]
    return Tensor._from_op(out_data, parents, op, backward)


class LayerNorm(Module):
    """
    Applies Layer Normalization over a mini-batch of inputs:
    y = ((x - E[x]) / sqrt(Var[x] + eps)) * gamma + beta
    """

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            self.normalized_shape = (normalized_shape,)
        else:
            self.normalized_shape = tuple(normalized_shape)

        self.eps = float(eps)
        self.elementwise_affine = elementwise_affine

        if self.elementwise_affine:
            self.weight = Tensor(
                np.ones(self.normalized_shape, dtype=np.float64),
                requires_grad=True,
                name="weight",
            )
            self.bias = Tensor(
                np.zeros(self.normalized_shape, dtype=np.float64),
                requires_grad=True,
                name="bias",
            )
        else:
            self.weight = None
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        norm_dims = len(self.normalized_shape)
        if x.shape[-norm_dims:] != self.normalized_shape:
            raise ValueError(
                f"Expected trailing dimensions {self.normalized_shape}, got shape {x.shape}"
            )
        axes = tuple(range(x.ndim - norm_dims, x.ndim))
        return _normalize(
            x,
            mean=x.data.mean(axis=axes, keepdims=True),
            var=x.data.var(axis=axes, keepdims=True),
            eps=self.eps,
            weight=self.weight,
            bias=self.bias,
            affine_shape=(1,) * (x.ndim - norm_dims) + self.normalized_shape,
            stats_axes=axes,
            op="LayerNorm",
        )

    def __repr__(self) -> str:
        return (
            f"LayerNorm({self.normalized_shape}, "
            f"eps={self.eps}, elementwise_affine={self.elementwise_affine})"
        )


class BatchNorm1d(Module):
    """
    Applies Batch Normalization over a 2D or 3D input:
    y = ((x - E[x]) / sqrt(Var[x] + eps)) * gamma + beta
    Maintains running estimates of mean and variance during training.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = affine

        if self.affine:
            self.weight = Tensor(
                np.ones((num_features,), dtype=np.float64),
                requires_grad=True,
                name="weight",
            )
            self.bias = Tensor(
                np.zeros((num_features,), dtype=np.float64),
                requires_grad=True,
                name="bias",
            )
        else:
            self.weight = None
            self.bias = None

        self.running_mean: np.ndarray
        self.running_var: np.ndarray
        self.register_buffer("running_mean", np.zeros((num_features,), dtype=np.float64))
        self.register_buffer("running_var", np.ones((num_features,), dtype=np.float64))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input, got shape {x.shape}")
        if x.shape[1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} channels, got {x.shape[1]}"
            )

        axes = (0,) if x.ndim == 2 else (0, 2)
        stats_shape = (1, -1) if x.ndim == 2 else (1, -1, 1)

        if self.training:
            n = x.size // self.num_features
            if n < 2:
                raise ValueError(
                    f"BatchNorm1d needs more than one value per channel in training, got shape {x.shape}"
                )
            mean = x.data.mean(axis=axes, keepdims=True)
            var = x.data.var(axis=axes, keepdims=True)
            # As in PyTorch, the running variance is unbiased but the batch variance is not.
            m = self.momentum
            self.running_mean[...] = (1.0 - m) * self.running_mean + m * mean.reshape(-1)
            self.running_var[...] = (
                (1.0 - m) * self.running_var + m * var.reshape(-1) * n / (n - 1)
            )
        else:
            mean = self.running_mean.reshape(stats_shape)
            var = self.running_var.reshape(stats_shape)

        return _normalize(
            x,
            mean=mean,
            var=var,
            eps=self.eps,
            weight=self.weight,
            bias=self.bias,
            affine_shape=mean.shape,
            stats_axes=axes if self.training else None,
            op="BatchNorm1d",
        )

    def __repr__(self) -> str:
        return (
            f"BatchNorm1d({self.num_features}, eps={self.eps}, "
            f"momentum={self.momentum}, affine={self.affine})"
        )


class Flatten(Module):
    """
    Flattens contiguous dimensions into a tensor of shape (N, -1).
    """

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: Tensor) -> Tensor:
        start = self.start_dim if self.start_dim >= 0 else x.ndim + self.start_dim
        end = self.end_dim if self.end_dim >= 0 else x.ndim + self.end_dim
        if end < start:
            raise ValueError(f"Flatten end_dim ({end}) < start_dim ({start})")

        new_shape = (
            x.shape[:start]
            + (int(np.prod(x.shape[start : end + 1])),)
            + x.shape[end + 1 :]
        )
        return x.reshape(new_shape)

    def __repr__(self) -> str:
        return f"Flatten(start_dim={self.start_dim}, end_dim={self.end_dim})"


# =========================================================================
# Convolution & Pooling Modules
# =========================================================================

def _windows(
    x: np.ndarray,
    kernel: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    fill: float = 0.0,
) -> np.ndarray:
    """Returns a view of every kernel-sized patch, shaped (N, C, H_out, W_out, kh, kw)."""
    (kh, kw), (sh, sw), (ph, pw) = kernel, stride, padding
    x = x.astype(np.float64, copy=False)  # integer images could not hold a fill of -inf
    if ph or pw:
        x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=fill)
    if x.shape[2] < kh or x.shape[3] < kw:
        raise ValueError(f"Kernel {kernel} is larger than the padded input {x.shape[2:]}")
    return sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]


def _fold(
    patches: np.ndarray,
    x_shape: tuple[int, ...],
    stride: tuple[int, int],
    padding: tuple[int, int],
) -> np.ndarray:
    """Adds patches shaped like `_windows` output back into an image: the adjoint of `_windows`."""
    n, c, h, w = x_shape
    h_out, w_out, kh, kw = patches.shape[2:]
    (sh, sw), (ph, pw) = stride, padding
    out = np.zeros((n, c, h + 2 * ph, w + 2 * pw))
    for i in range(kh):
        for j in range(kw):
            out[:, :, i : i + h_out * sh : sh, j : j + w_out * sw : sw] += patches[..., i, j]
    return out[:, :, ph : ph + h, pw : pw + w]


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return (value, value) if isinstance(value, int) else tuple(value)


class Conv2d(Module):
    """
    Applies a 2D convolution over an input signal composed of several input planes.
    Input shape: (N, C_in, H_in, W_in)
    Output shape: (N, C_out, H_out, W_out)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)

        kh, kw = self.kernel_size
        k = 1.0 / np.sqrt(in_channels * kh * kw)
        weight_data = np.random.uniform(-k, k, size=(out_channels, in_channels, kh, kw))
        self.weight = Tensor(weight_data, requires_grad=True, name="weight")

        if bias:
            bias_data = np.random.uniform(-k, k, size=(out_channels,))
            self.bias: Tensor | None = Tensor(bias_data, requires_grad=True, name="bias")
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input (N, C, H, W), got shape {x.shape}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, but got {x.shape[1]}"
            )

        n = x.shape[0]
        c_out = self.out_channels
        windows = _windows(x.data, self.kernel_size, self.stride, self.padding)
        h_out, w_out = windows.shape[2:4]

        # One row per output position, so the convolution is a single matrix product.
        rows = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, -1)
        kernels = self.weight.data.reshape(c_out, -1)
        out_rows = rows @ kernels.T
        if self.bias is not None:
            out_rows = out_rows + self.bias.data

        def backward(g: np.ndarray) -> None:
            g_rows = g.transpose(0, 2, 3, 1).reshape(-1, c_out)
            if self.bias is not None:
                self.bias._accumulate(g_rows.sum(axis=0))
            if self.weight.requires_grad:
                self.weight._accumulate((g_rows.T @ rows).reshape(self.weight.shape))
            if x.requires_grad:
                patches = (g_rows @ kernels).reshape(n, h_out, w_out, x.shape[1], *self.kernel_size)
                x._accumulate(
                    _fold(patches.transpose(0, 3, 1, 2, 4, 5), x.shape, self.stride, self.padding)
                )

        parents = [t for t in (x, self.weight, self.bias) if t is not None]
        out_data = out_rows.reshape(n, h_out, w_out, c_out).transpose(0, 3, 1, 2)
        return Tensor._from_op(out_data, parents, "Conv2d", backward)

    def __repr__(self) -> str:
        return (
            f"Conv2d({self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, bias={self.bias is not None})"
        )


class MaxPool2d(Module):
    """
    Applies a 2D max pooling over an input signal composed of several input planes.
    Input shape: (N, C, H, W)
    """

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.stride = self.kernel_size if stride is None else _pair(stride)
        self.padding = _pair(padding)
        if any(p > k // 2 for p, k in zip(self.padding, self.kernel_size, strict=True)):
            # Larger padding would create windows with no real value in them.
            raise ValueError(f"Padding {self.padding} exceeds half of kernel {self.kernel_size}")

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input (N, C, H, W), got shape {x.shape}")

        windows = _windows(x.data, self.kernel_size, self.stride, self.padding, fill=-np.inf)
        flat = windows.reshape(*windows.shape[:4], -1)
        winners = flat.argmax(axis=-1)[..., np.newaxis]

        def backward(g: np.ndarray) -> None:
            patches = np.zeros(flat.shape)
            np.put_along_axis(patches, winners, g[..., np.newaxis], axis=-1)
            x._accumulate(_fold(patches.reshape(windows.shape), x.shape, self.stride, self.padding))

        out_data = np.take_along_axis(flat, winners, axis=-1)[..., 0]
        return Tensor._from_op(out_data, (x,), "MaxPool2d", backward)

    def __repr__(self) -> str:
        return (
            f"MaxPool2d(kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding})"
        )


class Softmax(Module):
    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        shifted = x.data - np.max(x.data, axis=self.dim, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=self.dim, keepdims=True)

        def backward(g: np.ndarray) -> None:
            x._accumulate(probs * (g - np.sum(g * probs, axis=self.dim, keepdims=True)))

        return Tensor._from_op(probs, (x,), "Softmax", backward)

    def __repr__(self) -> str:
        return f"Softmax(dim={self.dim})"


class Sequential(Module):
    def __init__(self, *layers: Module | Sequence[Module]) -> None:
        super().__init__()
        if len(layers) == 1 and isinstance(layers[0], (list, tuple)):
            self.layers: list[Module] = list(layers[0])
        else:
            self.layers = list(layers)
        for layer in self.layers:
            if not isinstance(layer, Module):
                raise TypeError(f"Sequential expects Module instances, got {type(layer).__name__}")

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def named_modules(
        self, prefix: str = "", memo: set[int] | None = None
    ):
        if memo is None:
            memo = set()
        if id(self) in memo:
            return
        memo.add(id(self))
        yield prefix, self
        for idx, layer in enumerate(self.layers):
            sub_prefix = f"{prefix}.{idx}" if prefix else str(idx)
            yield from layer.named_modules(sub_prefix, memo)

    def __getitem__(self, idx: int) -> Module:
        return self.layers[idx]

    def __len__(self) -> int:
        return len(self.layers)

    def __repr__(self) -> str:
        layer_lines = "\n".join(f"  ({i}): {layer}" for i, layer in enumerate(self.layers))
        return f"Sequential(\n{layer_lines}\n)"
