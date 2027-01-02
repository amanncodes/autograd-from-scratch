"""Optimisers against PyTorch, dropout, schedules and early stopping."""

import numpy as np
import pytest

from autograd_from_scratch import Tensor, Value
from autograd_from_scratch.nn import OPTIMISERS, TensorMLP
from autograd_from_scratch.train.schedules import EarlyStopping, learning_rate


def torch_optimiser(torch, name, params):
    common = dict(lr=0.05, weight_decay=0.1)
    if name == "momentum":
        return torch.optim.SGD(params, momentum=0.9, **common)
    kinds = {"sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop, "adam": torch.optim.Adam}
    return kinds[name](params, **common)


@pytest.mark.parametrize("name", OPTIMISERS)
def test_matches_pytorch(name):
    torch = pytest.importorskip("torch")
    start = np.array([1.5, -2.0, 0.5])
    mine = Tensor(start)
    theirs = torch.tensor(start, requires_grad=True)
    own = OPTIMISERS[name]([mine], lr=0.05, weight_decay=0.1)
    reference = torch_optimiser(torch, name, [theirs])
    for _ in range(20):
        own.zero_grad()
        ((mine - 1.0) ** 4).sum().backward()
        own.step()
        reference.zero_grad()
        ((theirs - 1.0) ** 4).sum().backward()
        reference.step()
    np.testing.assert_allclose(mine.data, theirs.detach().numpy(), atol=1e-9)


@pytest.mark.parametrize("name", OPTIMISERS)
def test_works_on_scalar_values(name):
    w = Value(3.0)
    optimiser = OPTIMISERS[name]([w], lr=0.05)
    for _ in range(30):
        optimiser.zero_grad()
        (w * w).backward()
        optimiser.step()
    assert abs(w.data) < 3.0


def test_dropout_is_off_unless_training():
    model = TensorMLP(2, [50, 1], seed=0, dropout=0.5)
    x = np.ones((4, 2))
    assert np.array_equal(model(x).data, model(x).data)
    model.training = True
    assert not np.array_equal(model(x).data, model(x).data)


def test_dropout_rate_is_checked():
    with pytest.raises(ValueError):
        TensorMLP(2, [3, 1], dropout=1.0)


def test_schedules():
    assert learning_rate("constant", 0.1, 50, 100) == 0.1
    assert learning_rate("step", 0.8, 0, 100) == 0.8
    assert learning_rate("step", 0.8, 99, 100) == 0.1
    assert learning_rate("cosine", 1.0, 0, 100) == pytest.approx(1.0)
    assert learning_rate("cosine", 1.0, 99, 100) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        learning_rate("other", 1.0, 0, 10)


def test_early_stopping_restores_the_best_weights():
    p = Tensor([1.0])
    stopper = EarlyStopping([p], patience=2)
    assert not stopper.update(0.5, 1)
    p.data = p.data + 1
    assert not stopper.update(0.9, 2)
    assert stopper.update(0.8, 3)
    stopper.restore()
    assert p.data[0] == 1.0
