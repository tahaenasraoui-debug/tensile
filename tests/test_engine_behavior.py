"""Cases where the engine used to return a wrong answer without raising."""

import gc
import weakref

import numpy as np
import pytest
from test_gradcheck import assert_gradcheck

from tensile import Tensor, nn, no_grad, optim


def check(func, values: np.ndarray) -> None:
    x = Tensor(values, requires_grad=True)
    assert_gradcheck(lambda: func(x), [x])


def test_numpy_array_on_the_left_stays_in_the_graph() -> None:
    x = Tensor(np.ones((3, 2)), requires_grad=True)
    left = np.arange(6.0).reshape(2, 3)

    for out in (np.ones((3, 2)) * x, np.ones((3, 2)) - x, 2.0 ** x, left @ x):
        assert isinstance(out, Tensor)
        assert out.requires_grad

    (left @ x).sum().backward()
    np.testing.assert_allclose(x.grad, np.repeat(left.sum(axis=0)[:, None], 2, axis=1))


def test_optimizer_does_not_write_into_the_callers_array() -> None:
    initial = np.array([1.0, 2.0])
    x = Tensor(initial, requires_grad=True)
    (x * x).sum().backward()
    optim.SGD([x], lr=0.1).step()
    np.testing.assert_array_equal(initial, [1.0, 2.0])
    np.testing.assert_allclose(x.data, [0.8, 1.6])


def test_backward_on_a_leaf_accumulates_and_copies_the_seed() -> None:
    seed = np.ones(3)
    x = Tensor(np.zeros(3), requires_grad=True)
    x.backward(seed)
    x.backward(seed)
    np.testing.assert_array_equal(x.grad, [2.0, 2.0, 2.0])
    np.testing.assert_array_equal(seed, [1.0, 1.0, 1.0])


def test_shared_gradient_buffers_are_not_corrupted() -> None:
    # Add hands the same array to both parents; `a` then receives a second contribution.
    x = Tensor([2.0], requires_grad=True)
    a, b = x * 1.0, x * 1.0
    (a + b + a).backward()
    np.testing.assert_array_equal(a.grad, [2.0])
    np.testing.assert_array_equal(b.grad, [1.0])
    np.testing.assert_array_equal(x.grad, [3.0])


def test_power_edge_cases() -> None:
    x = Tensor([0.0, 2.0], requires_grad=True)
    (x ** 0).sum().backward()
    np.testing.assert_array_equal(x.grad, [0.0, 0.0])
    np.testing.assert_allclose((Tensor([1, 2]) ** -1).data, [1.0, 0.5])


def test_cross_entropy_rejects_bad_labels() -> None:
    logits = Tensor(np.zeros((2, 3)), requires_grad=True)
    for bad in ([0, -1], [0, 3], [0.5, 1.0], [0, 1, 2]):
        with pytest.raises(ValueError):
            nn.cross_entropy(logits, np.array(bad))


def test_cross_entropy_single_sample_and_unnormalized_targets() -> None:
    z = np.array([0.3, -1.2, 2.0])
    single = Tensor(z, requires_grad=True)
    batched = Tensor(z[None], requires_grad=True)
    loss = nn.cross_entropy(single, 1)
    loss.backward()
    nn.cross_entropy(batched, np.array([1])).backward()
    np.testing.assert_allclose(single.grad, batched.grad[0])

    targets = np.array([[0.2, 0.5, 0.9], [1.0, 0.0, 0.0]])
    check(lambda t: nn.cross_entropy(t, targets), np.random.default_rng(0).normal(size=(2, 3)))


def test_cross_entropy_ignores_impossible_class_with_zero_target() -> None:
    loss = nn.cross_entropy(Tensor(np.array([[0.0, -np.inf]])), np.array([[1.0, 0.0]]))
    assert loss.item() == 0.0


def test_mse_rejects_silent_broadcasting() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        nn.mse_loss(Tensor(np.zeros((4, 1)), requires_grad=True), np.zeros(4))


def test_constructor_and_shape_errors() -> None:
    with pytest.raises(TypeError, match="Module"):
        nn.Sequential(nn.ReLU(), lambda x: x)
    with pytest.raises(ValueError, match="no parameters"):
        optim.SGD(nn.ReLU().parameters())
    with pytest.raises(ValueError, match="larger than"):
        nn.Conv2d(1, 1, 3)(Tensor(np.zeros((1, 1, 2, 2))))
    with pytest.raises(ValueError, match="more than one value"):
        nn.BatchNorm1d(2)(Tensor(np.zeros((1, 2))))
    with pytest.raises(ValueError, match="trailing dimensions"):
        nn.LayerNorm(4)(Tensor(np.zeros((2, 1))))
    with pytest.raises(ValueError, match="exceeds half"):
        nn.MaxPool2d(2, padding=2)


def test_exp_log_and_indexing_gradcheck() -> None:
    x = np.random.default_rng(1).uniform(0.5, 2.0, size=(4, 3))
    check(lambda t: (t.exp() * t.log()).sum(), x)
    check(lambda t: (t[1:3, ::2] ** 2).sum(), x)
    check(lambda t: (t[np.array([0, 0, 2])] ** 2).sum(), x)
    check(lambda t: (t[t.data > 1.0] ** 2).sum(), x)


@pytest.mark.parametrize(
    "kernel,stride,padding,size",
    [(3, 2, 1, 8), (2, 3, 0, 8), (3, 1, 1, 5), ((1, 3), (2, 1), (0, 1), 6)],
)
def test_conv_and_pool_geometry_gradcheck(kernel, stride, padding, size) -> None:
    rng = np.random.default_rng(2)
    x = rng.permutation(2 * 2 * size * size).reshape(2, 2, size, size) / 50.0  # distinct values: no pooling ties
    conv = nn.Conv2d(2, 3, kernel, stride=stride, padding=padding)
    pool = nn.MaxPool2d(kernel, stride=stride, padding=padding)
    check(lambda t: (conv(t) ** 2).sum(), x)
    check(lambda t: (pool(t) ** 2).sum(), x)


def test_padded_pooling_accepts_integer_images() -> None:
    image = np.array([[[[-3, -1], [-4, -2]]]])
    np.testing.assert_array_equal(nn.MaxPool2d(2, padding=1)(Tensor(image)).data, [[[[-3, -1], [-4, -2]]]])


def test_no_grad_and_detach_record_nothing() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        y = nn.LeakyReLU()(x * 2.0)
    assert not y.requires_grad and y._parents == ()

    with pytest.raises(ZeroDivisionError), no_grad():
        raise ZeroDivisionError
    assert (x * 2.0).requires_grad, "recording must resume after an exception"

    (x * x.detach()).sum().backward()
    np.testing.assert_array_equal(x.grad, [1.0, 2.0])


def test_graph_is_freed_without_the_garbage_collector() -> None:
    layers = nn.Sequential(
        nn.Conv2d(1, 2, 3), nn.MaxPool2d(2), nn.Flatten(), nn.LayerNorm(8), nn.LeakyReLU(),
        nn.Dropout(0.2), nn.BatchNorm1d(8), nn.Linear(8, 3), nn.Softmax(),
    )
    gc.collect()
    gc.disable()
    try:
        out = layers(Tensor(np.random.randn(4, 1, 6, 6)))
        loss = nn.cross_entropy(out.sigmoid().tanh().gelu().relu(), np.zeros(4, dtype=int))
        loss.backward()
        refs = [weakref.ref(node) for node in loss._topological_sort() if node._op]
        assert len(refs) > 10
        del out, loss
        assert [r for r in refs if r() is not None] == []
    finally:
        gc.enable()


def test_dropping_a_very_deep_graph_does_not_crash() -> None:
    x = Tensor([1.0], requires_grad=True)
    y = x
    for _ in range(100_000):
        y = y + 0.0
    y.backward()
    del y
    np.testing.assert_array_equal(x.grad, [1.0])
