# tensile/tensor.py
"""
Tensor and reverse-mode autograd.

Every operation builds its result with `Tensor._from_op`, passing a `backward(grad)`
function that receives the gradient of the result and adds to the gradients of its
inputs. That function must not capture the result itself: if it did, each node would
sit in a reference cycle and finished graphs would linger until the garbage collector
ran, instead of being freed as soon as the loss goes out of scope.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, Union

import numpy as np

ArrayLike = Union[int, float, list, np.ndarray, "Tensor"]


def unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Sums `grad` over the axes that broadcasting added or stretched, giving `target_shape`."""
    if grad.shape == target_shape:
        return grad

    # 1. Contract leading dimensions added by broadcasting
    ndim_diff = grad.ndim - len(target_shape)
    if ndim_diff > 0:
        grad = grad.sum(axis=tuple(range(ndim_diff)))

    # 2. Sum across singleton dimensions (where target_shape[i] == 1 and grad.shape[i] > 1)
    singleton_axes = tuple(
        i for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape, strict=True))
        if t_dim == 1 and g_dim > 1
    )
    if singleton_axes:
        grad = grad.sum(axis=singleton_axes, keepdims=True)

    return grad.reshape(target_shape)


_grad_enabled: bool = True


@contextlib.contextmanager
def no_grad() -> Iterator[None]:
    """Disables graph recording inside the block. Use it for evaluation."""
    global _grad_enabled
    previous = _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = previous


def _normalize_axes(axis: int | tuple[int, ...], ndim: int) -> tuple[int, ...]:
    axes = axis if isinstance(axis, tuple) else (axis,)
    return tuple(int(a) % ndim for a in axes)


class Tensor:
    """A NumPy array that records the operations applied to it, so gradients can flow back."""

    _id_counter: int = 0

    # Makes `ndarray + Tensor` call Tensor.__radd__. Without it NumPy loops over the array
    # and returns an object array of Tensors, silently dropping the graph.
    __array_ufunc__ = None

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _prev: Iterable[Tensor] = (),
        _op: str = "",
        name: str = "",
    ) -> None:
        Tensor._id_counter += 1
        self._id: int = Tensor._id_counter
        self.name: str = name

        raw = data.data.copy() if isinstance(data, Tensor) else np.asarray(data)
        is_leaf = not _op
        if requires_grad or raw.dtype.kind not in "iub":
            # Trainable leaves own their memory: optimizers update them in place and must
            # not write into an array the caller still holds.
            raw = raw.astype(np.float64, copy=requires_grad and is_leaf)

        self.data: np.ndarray = raw
        self.requires_grad: bool = bool(requires_grad)
        # Leaves start at zero; results of operations have no gradient until backward().
        self.grad: np.ndarray | None = (
            np.zeros_like(self.data) if self.requires_grad and is_leaf else None
        )
        self._parents: tuple[Tensor, ...] = tuple(_prev)
        self._op: str = _op
        self._backward: Callable[[np.ndarray], None] | None = None

    @classmethod
    def _from_op(
        cls,
        data: np.ndarray,
        parents: Sequence[Tensor],
        op: str,
        backward: Callable[[np.ndarray], None],
        name: str = "",
    ) -> Tensor:
        """Wraps the result of an operation, recording it only if a parent needs gradients."""
        track = _grad_enabled and any(p.requires_grad for p in parents)
        out = cls(data, requires_grad=track, _prev=parents if track else (), _op=op, name=name)
        if track:
            out._backward = backward
        return out

    # -------------------------------------------------------------------------
    # Properties & conversions
    # -------------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def T(self) -> Tensor:
        return self.transpose()

    @property
    def creator(self) -> str:
        return self._op

    @property
    def _prev(self) -> set[Tensor]:
        return set(self._parents)

    def item(self) -> float:
        """Returns the value of a single-element tensor as a Python number."""
        return self.data.item()

    def numpy(self) -> np.ndarray:
        """Returns the underlying array (not a copy)."""
        return self.data

    def detach(self) -> Tensor:
        """Returns a tensor sharing this data but cut off from the graph."""
        return Tensor(self.data, requires_grad=False)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        arr = self.data if dtype is None else self.data.astype(dtype, copy=False)
        return arr.copy() if copy else arr

    def __len__(self) -> int:
        return len(self.data)

    def __bool__(self) -> bool:
        return bool(self.data)

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other

    def __repr__(self) -> str:
        op_str = f", creator='{self._op}'" if self._op else ""
        return (
            f"Tensor({np.array2string(self.data, separator=', ', prefix='Tensor(')}, "
            f"requires_grad={self.requires_grad}{op_str})"
        )

    @staticmethod
    def _ensure_tensor(val: ArrayLike) -> Tensor:
        return val if isinstance(val, Tensor) else Tensor(val, requires_grad=False)

    # -------------------------------------------------------------------------
    # Backward pass
    # -------------------------------------------------------------------------
    def zero_grad(self) -> None:
        """Resets the gradient to zero."""
        self.grad = np.zeros_like(self.data, dtype=np.float64) if self.requires_grad else None

    def _accumulate(self, grad: np.ndarray) -> None:
        """Adds `grad`, reduced to this tensor's shape. Does nothing if no gradient is needed."""
        if not self.requires_grad:
            return
        grad = unbroadcast(grad, self.shape)
        if self.grad is None:
            # Not copied: `grad` may be shared with another node, so it is never modified in
            # place below. Leaves always own a buffer and take the other branches.
            self.grad = grad if self._parents else grad.copy()
        elif self._parents:
            self.grad = self.grad + grad
        else:
            self.grad += grad

    def _topological_sort(self) -> list[Tensor]:
        """Returns the graph's nodes with every parent before its children."""
        topo: list[Tensor] = []
        visited: set[int] = set()
        # Iterative rather than recursive, so long chains do not hit the recursion limit.
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for parent in reversed(node._parents):
                if id(parent) not in visited:
                    stack.append((parent, False))
        return topo

    def backward(self, grad: np.ndarray | None = None) -> None:
        """
        Computes the gradient of this tensor with respect to every tensor it was built from.
        Leaf gradients accumulate across calls until `zero_grad()`.
        """
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward() on a Tensor with requires_grad=False.")

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "Grad can be implicitly created only for scalar outputs (size == 1)."
                )
            seed_grad = np.ones_like(self.data)
        else:
            seed_grad = np.array(grad, dtype=np.float64)
            if seed_grad.shape != self.data.shape:
                raise ValueError(
                    f"Seed grad shape {seed_grad.shape} does not match Tensor shape {self.data.shape}."
                )

        topo = self._topological_sort()
        for node in topo:
            if node._parents:
                # Results restart on each pass so a second backward() does not propagate
                # gradients left over from the first.
                node.grad = None

        self._accumulate(seed_grad)
        for node in reversed(topo):
            if node._backward is not None and node.grad is not None:
                node._backward(node.grad)

    # -------------------------------------------------------------------------
    # Arithmetic
    # -------------------------------------------------------------------------
    def __add__(self, other: ArrayLike) -> Tensor:
        other_t = self._ensure_tensor(other)

        def backward(g: np.ndarray) -> None:
            self._accumulate(g)
            other_t._accumulate(g)

        return Tensor._from_op(self.data + other_t.data, (self, other_t), "Add", backward)

    def __radd__(self, other: ArrayLike) -> Tensor:
        return self + other

    def __neg__(self) -> Tensor:
        def backward(g: np.ndarray) -> None:
            self._accumulate(-g)

        return Tensor._from_op(-self.data, (self,), "Neg", backward)

    def __sub__(self, other: ArrayLike) -> Tensor:
        other_t = self._ensure_tensor(other)

        def backward(g: np.ndarray) -> None:
            self._accumulate(g)
            other_t._accumulate(-g)

        return Tensor._from_op(self.data - other_t.data, (self, other_t), "Sub", backward)

    def __rsub__(self, other: ArrayLike) -> Tensor:
        return self._ensure_tensor(other) - self

    def __mul__(self, other: ArrayLike) -> Tensor:
        other_t = self._ensure_tensor(other)

        def backward(g: np.ndarray) -> None:
            if self.requires_grad:
                self._accumulate(g * other_t.data)
            if other_t.requires_grad:
                other_t._accumulate(g * self.data)

        return Tensor._from_op(self.data * other_t.data, (self, other_t), "Mul", backward)

    def __rmul__(self, other: ArrayLike) -> Tensor:
        return self * other

    def __truediv__(self, other: ArrayLike) -> Tensor:
        other_t = self._ensure_tensor(other)

        def backward(g: np.ndarray) -> None:
            if self.requires_grad:
                self._accumulate(g / other_t.data)
            if other_t.requires_grad:
                other_t._accumulate(-g * self.data / (other_t.data ** 2))

        return Tensor._from_op(self.data / other_t.data, (self, other_t), "Div", backward)

    def __rtruediv__(self, other: ArrayLike) -> Tensor:
        return self._ensure_tensor(other) / self

    def __pow__(self, exponent: ArrayLike) -> Tensor:
        exp_t = self._ensure_tensor(exponent)
        op = f"Pow({exponent})" if isinstance(exponent, (int, float)) else "Pow"
        # Always float: NumPy refuses negative powers of integer arrays.
        out_data = np.power(self.data, exp_t.data, dtype=np.float64)

        def backward(g: np.ndarray) -> None:
            if self.requires_grad:
                # d(x^0)/dx is 0 everywhere, but 0 * 0^-1 evaluates to nan at x = 0.
                reduced = np.where(exp_t.data == 0, 1.0, exp_t.data - 1.0)
                self._accumulate(g * exp_t.data * np.power(self.data, reduced, dtype=np.float64))
            if exp_t.requires_grad:
                safe_base = np.where(self.data > 0.0, self.data, 1.0)
                exp_t._accumulate(g * out_data * np.log(safe_base))

        return Tensor._from_op(out_data, (self, exp_t), op, backward)

    def __rpow__(self, other: ArrayLike) -> Tensor:
        return self._ensure_tensor(other) ** self

    def __matmul__(self, other: ArrayLike) -> Tensor:
        other_t = self._ensure_tensor(other)

        def backward(g: np.ndarray) -> None:
            # Treat 1-D operands as a row (left) or column (right) matrix, then drop the axis.
            a_1d, b_1d = self.ndim == 1, other_t.ndim == 1
            a = self.data[np.newaxis, :] if a_1d else self.data
            b = other_t.data[:, np.newaxis] if b_1d else other_t.data
            if b_1d:
                g = np.expand_dims(g, axis=-1)
            if a_1d:
                g = np.expand_dims(g, axis=-2)

            if self.requires_grad:
                grad_a = g @ np.swapaxes(b, -1, -2)
                self._accumulate(grad_a.squeeze(axis=-2) if a_1d else grad_a)
            if other_t.requires_grad:
                grad_b = np.swapaxes(a, -1, -2) @ g
                other_t._accumulate(grad_b.squeeze(axis=-1) if b_1d else grad_b)

        return Tensor._from_op(self.data @ other_t.data, (self, other_t), "MatMul", backward)

    def __rmatmul__(self, other: ArrayLike) -> Tensor:
        return self._ensure_tensor(other) @ self

    # -------------------------------------------------------------------------
    # Elementwise functions
    # -------------------------------------------------------------------------
    def exp(self) -> Tensor:
        out_data = np.exp(self.data)

        def backward(g: np.ndarray) -> None:
            self._accumulate(g * out_data)

        return Tensor._from_op(out_data, (self,), "Exp", backward)

    def log(self) -> Tensor:
        def backward(g: np.ndarray) -> None:
            self._accumulate(g / self.data)

        return Tensor._from_op(np.log(self.data), (self,), "Log", backward)

    def relu(self) -> Tensor:
        def backward(g: np.ndarray) -> None:
            self._accumulate(g * (self.data > 0.0))

        return Tensor._from_op(np.maximum(0.0, self.data), (self,), "ReLU", backward)

    def sigmoid(self) -> Tensor:
        # exp(-|x|) never overflows, whichever sign x has.
        decay = np.exp(-np.abs(self.data))
        sig = np.where(self.data >= 0.0, 1.0, decay) / (1.0 + decay)

        def backward(g: np.ndarray) -> None:
            self._accumulate(g * sig * (1.0 - sig))

        return Tensor._from_op(sig, (self,), "Sigmoid", backward)

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)

        def backward(g: np.ndarray) -> None:
            self._accumulate(g * (1.0 - t ** 2))

        return Tensor._from_op(t, (self,), "Tanh", backward)

    def gelu(self) -> Tensor:
        """
        GELU with the tanh approximation, as in `torch.nn.GELU(approximate="tanh")`:
        0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        """
        x = self.data
        c, alpha = np.sqrt(2.0 / np.pi), 0.044715
        t = np.tanh(c * (x + alpha * x ** 3))

        def backward(g: np.ndarray) -> None:
            d_inner = c * (1.0 + 3.0 * alpha * x ** 2)
            self._accumulate(g * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * d_inner))

        return Tensor._from_op(0.5 * x * (1.0 + t), (self,), "GELU", backward)

    # -------------------------------------------------------------------------
    # Reductions, shapes & indexing
    # -------------------------------------------------------------------------
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        def backward(g: np.ndarray) -> None:
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis=_normalize_axes(axis, self.ndim))
            self._accumulate(np.broadcast_to(g, self.shape))

        return Tensor._from_op(self.data.sum(axis=axis, keepdims=keepdims), (self,), "Sum", backward)

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out_data = self.data.mean(axis=axis, keepdims=keepdims)

        def backward(g: np.ndarray) -> None:
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis=_normalize_axes(axis, self.ndim))
            count = self.data.size / max(1, out_data.size)
            self._accumulate(np.broadcast_to(g / count, self.shape))

        return Tensor._from_op(out_data, (self,), "Mean", backward)

    def reshape(self, *shape: int | Sequence[int]) -> Tensor:
        target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape

        def backward(g: np.ndarray) -> None:
            self._accumulate(g.reshape(self.shape))

        return Tensor._from_op(self.data.reshape(tuple(target)), (self,), "Reshape", backward)

    def transpose(self, *axes: int | Sequence[int] | None) -> Tensor:
        """Permutes the axes, or reverses them when called without arguments."""
        if len(axes) == 1 and (axes[0] is None or isinstance(axes[0], (tuple, list))):
            axes = tuple(axes[0] or ())
        perm = _normalize_axes(axes, self.ndim) if axes else tuple(reversed(range(self.ndim)))

        def backward(g: np.ndarray) -> None:
            self._accumulate(g.transpose(np.argsort(perm)))

        return Tensor._from_op(self.data.transpose(perm), (self,), "Transpose", backward)

    def __getitem__(self, index: Any) -> Tensor:
        """Supports slices, integers, masks and integer arrays, like NumPy."""
        def unwrap(i: Any) -> Any:
            return i.data if isinstance(i, Tensor) else i

        key = tuple(unwrap(i) for i in index) if isinstance(index, tuple) else unwrap(index)

        def backward(g: np.ndarray) -> None:
            full = np.zeros(self.shape)
            # Not `full[key] += g`: that would count an index listed twice only once.
            np.add.at(full, key, g)
            self._accumulate(full)

        return Tensor._from_op(self.data[key], (self,), "Index", backward)

    # -------------------------------------------------------------------------
    # Graph export for the web visualizer
    # -------------------------------------------------------------------------
    def to_graph_dict(self) -> dict[str, Any]:
        """
        Describes the graph behind this tensor as JSON-serializable data.

        `nodes` lists every tensor with each one after its parents; `parents` holds node ids.
        `backward_order` lists the ids of operation results in the order backward() visits them.
        Ids are positions in the graph, so rebuilding the same graph gives the same ids.
        """
        topo = self._topological_sort()
        ids = {id(t): i for i, t in enumerate(topo)}

        def summary(values: np.ndarray | None) -> dict[str, float] | None:
            if values is None or values.size == 0:
                return None
            return {
                "min": float(values.min()),
                "max": float(values.max()),
                "norm": float(np.linalg.norm(values)),
            }

        nodes = [
            {
                "id": i,
                "op": t._op,
                "name": t.name,
                "shape": list(t.shape),
                "requires_grad": t.requires_grad,
                "parents": [ids[id(p)] for p in t._parents],
                "value": summary(t.data),
                "grad": summary(t.grad),
            }
            for i, t in enumerate(topo)
        ]
        backward_order = [n["id"] for n in reversed(nodes) if n["op"]]
        return {"nodes": nodes, "backward_order": backward_order}
