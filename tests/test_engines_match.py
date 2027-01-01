"""The v4 'done when' check: both engines train the same model the same way."""

import numpy as np
import pytest

from autograd_from_scratch.data import moons
from autograd_from_scratch.nn import MLP, TensorMLP
from autograd_from_scratch.train import train


@pytest.mark.parametrize("loss", ["bce", "mse"])
def test_same_weights_after_training(loss):
    inputs, labels = moons(n=40, seed=1)
    scalar = MLP(2, [6, 6, 1], seed=1)
    tensor = TensorMLP(2, [6, 6, 1], seed=1)
    kwargs = dict(epochs=5, batch_size=8, lr=0.1, loss=loss, seed=1)
    first = train(scalar, inputs, labels, **kwargs)
    second = train(tensor, inputs, labels, **kwargs)

    assert first.loss == pytest.approx(second.loss, abs=1e-9)
    assert first.accuracy == second.accuracy
    for layer, dense in zip(scalar.layers, tensor.layers):
        weights = [[w.data for w in n.weights] for n in layer.neurons]
        np.testing.assert_allclose(dense.weight.data.T, weights, atol=1e-9)


def test_tensor_model_has_the_same_size():
    model = TensorMLP(2, [16, 16, 1], seed=0)
    assert sum(p.data.size for p in model.parameters()) == 337


def test_tensor_model_learns_moons():
    inputs, labels = moons(n=100, seed=0)
    model = TensorMLP(2, [16, 16, 1], seed=0)
    history = train(model, inputs, labels, epochs=100, lr=0.5)
    assert history.accuracy[-1] > 0.95
