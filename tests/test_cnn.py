"""Convolution, pooling and sine against PyTorch, and the digit helpers."""

import numpy as np
import pytest

from autograd_from_scratch import Tensor
from autograd_from_scratch.data.images import centre_digit
from autograd_from_scratch.nn import CNN

rng = np.random.default_rng(0)


@pytest.mark.parametrize("size, padding", [(3, 0), (3, 1), (5, 2)])
def test_conv2d_matches_pytorch(size, padding):
    torch = pytest.importorskip("torch")
    x, w, b = rng.normal(size=(2, 3, 6, 7)), rng.normal(size=(4, 3, size, size)), rng.normal(size=4)
    mine = [Tensor(a) for a in (x, w, b)]
    out = mine[0].conv2d(mine[1], mine[2], padding)
    (out**2).sum().backward()
    theirs = [torch.tensor(a, requires_grad=True) for a in (x, w, b)]
    expected = torch.nn.functional.conv2d(*theirs, padding=padding)
    (expected**2).sum().backward()
    np.testing.assert_allclose(out.data, expected.detach().numpy(), atol=1e-9)
    for a, t in zip(mine, theirs):
        np.testing.assert_allclose(a.grad, t.grad.numpy(), atol=1e-8)


def test_max_pool_and_sin_match_pytorch():
    torch = pytest.importorskip("torch")
    x = rng.normal(size=(2, 3, 4, 6))
    mine, theirs = Tensor(x), torch.tensor(x, requires_grad=True)
    (mine.max_pool2d().sin() ** 2).sum().backward()
    (torch.nn.functional.max_pool2d(theirs, 2).sin() ** 2).sum().backward()
    np.testing.assert_allclose(mine.grad, theirs.grad.numpy(), atol=1e-9)


def test_bad_shapes_are_rejected():
    with pytest.raises(ValueError):
        Tensor(np.zeros((1, 2, 4, 4))).conv2d(np.zeros((1, 3, 3, 3)))
    with pytest.raises(ValueError):
        Tensor(np.zeros((1, 1, 5, 5))).max_pool2d()


def test_cnn_shape():
    maps = []
    out = CNN()(np.zeros((2, 1, 28, 28)), keep=maps)
    assert out.shape == (2, 10)
    assert [m.shape for m in maps] == [(2, 8, 28, 28), (2, 16, 14, 14)]


def test_centre_digit():
    drawing = np.zeros((100, 100))
    drawing[5:45, 60:70] = 1
    out = centre_digit(drawing)
    ys, xs = np.indices(out.shape)
    assert out.shape == (28, 28)
    assert (ys * out).sum() / out.sum() == pytest.approx(13.5, abs=1)
    assert (xs * out).sum() / out.sum() == pytest.approx(13.5, abs=1)
    assert centre_digit(np.zeros((56, 56))).sum() == 0


def test_finished_graphs_are_freed_at_once():
    """Without this, training on images runs out of memory."""
    import gc
    import weakref

    gc.disable()
    try:
        images = Tensor(np.zeros((2, 1, 28, 28)))
        out = CNN()(images).log_softmax().sum()
        out.backward()
        watch = weakref.ref(out)
        del out
        assert watch() is None
    finally:
        gc.enable()
