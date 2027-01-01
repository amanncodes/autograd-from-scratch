"""Tensor gradients, checked against finite differences and PyTorch."""

import numpy as np
import pytest

from autograd_from_scratch import Tensor
from autograd_from_scratch.nn import softmax_cross_entropy, tensor_bce

rng = np.random.default_rng(0)
A = rng.uniform(0.5, 1.5, (3, 4))
B = rng.uniform(0.5, 1.5, (4, 2))
ROW = rng.uniform(0.5, 1.5, (4,))
COLUMN = rng.uniform(0.5, 1.5, (3, 1))

# Each function works on both Tensors and torch tensors and returns one number.
CASES = {
    "add_broadcast_row": (lambda a, b: ((a + b) ** 2).sum(), [A, ROW]),
    "mul_broadcast_column": (lambda a, b: ((a * b) ** 2).sum(), [A, COLUMN]),
    "sub_and_div": (lambda a, b: ((a - b) / (a + b)).sum(), [A, ROW]),
    "number_on_the_left": (lambda a: (2 - 3 / a).sum(), [A]),
    "matmul": (lambda a, b: ((a @ b) ** 2).sum(), [A, B]),
    "sum_axis": (lambda a: (a.sum(axis=0) ** 2).sum(), [A]),
    "mean_axis_keepdims": (
        lambda a: ((a - a.mean(axis=1, keepdims=True)) ** 3).sum(),
        [A],
    ),
    "mean": (lambda a: a.mean(), [A]),
    "reshape": (lambda a, b: (a.reshape(2, 6) @ a.reshape(6, 2)).sum() + b.sum(), [A, ROW]),
    "tanh": (lambda a: a.tanh().sum(), [A]),
    "relu": (lambda a: (a - 1.0).relu().sum(), [A]),
    "exp_log": (lambda a: (a.exp() + 1).log().sum(), [A]),
    "reused": (lambda a: (a * a + a).sum(), [A]),
}


def analytic(fn, arrays):
    tensors = [Tensor(a) for a in arrays]
    out = fn(*tensors)
    out.backward()
    return out, [t.grad for t in tensors]


def numeric(fn, arrays, index, h=1e-5):
    grad = np.zeros_like(arrays[index])
    for position in np.ndindex(grad.shape):
        values = []
        for sign in (1, -1):
            moved = [a.copy() for a in arrays]
            moved[index][position] += sign * h
            values.append(float(fn(*map(Tensor, moved)).data))
        grad[position] = (values[0] - values[1]) / (2 * h)
    return grad


@pytest.mark.parametrize("name", CASES)
def test_matches_finite_differences(name):
    fn, arrays = CASES[name]
    _, grads = analytic(fn, arrays)
    for i, grad in enumerate(grads):
        assert grad.shape == arrays[i].shape
        np.testing.assert_allclose(grad, numeric(fn, arrays, i), atol=1e-6, rtol=0)


@pytest.mark.parametrize("name", CASES)
def test_matches_pytorch(name):
    torch = pytest.importorskip("torch")
    fn, arrays = CASES[name]
    out, grads = analytic(fn, arrays)
    tensors = [torch.tensor(a, requires_grad=True) for a in arrays]
    expected = fn(*tensors)
    expected.backward()
    assert float(out.data) == pytest.approx(expected.item(), abs=1e-9)
    for grad, tensor in zip(grads, tensors):
        np.testing.assert_allclose(grad, tensor.grad.numpy(), atol=1e-9, rtol=0)


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_softmax_cross_entropy_matches_pytorch(scale):
    torch = pytest.importorskip("torch")
    data, labels = rng.normal(size=(5, 3)) * scale, np.array([0, 2, 1, 1, 0])
    logits = Tensor(data)
    loss = softmax_cross_entropy(logits, labels)
    loss.backward()
    reference = torch.tensor(data, requires_grad=True)
    expected = torch.nn.functional.cross_entropy(reference, torch.tensor(labels))
    expected.backward()
    assert float(loss.data) == pytest.approx(expected.item())
    np.testing.assert_allclose(logits.grad, reference.grad.numpy(), atol=1e-9)


def test_wrong_shapes_raise():
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0]).backward()
    with pytest.raises(ValueError):
        Tensor([1.0]) @ Tensor([1.0])
    with pytest.raises(ValueError):
        tensor_bce(Tensor(np.zeros((3, 2))), [0, 1, 0])
    with pytest.raises(ValueError):
        softmax_cross_entropy(Tensor(np.zeros((2, 3))), [0, 3])


def test_numpy_array_on_the_left():
    out = np.ones(2) + Tensor([1.0, 2.0])
    assert isinstance(out, Tensor)
