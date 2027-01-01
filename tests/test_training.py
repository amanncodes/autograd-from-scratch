"""End-to-end training checks. These take a little while."""

import pytest

from autograd_from_scratch.data import DATASETS, xor
from autograd_from_scratch.nn import MLP
from autograd_from_scratch.train import train


def test_learns_xor_truth_table():
    inputs, labels = xor(4, noise=0)
    model = MLP(2, [4, 1], seed=0)
    history = train(model, inputs, labels, epochs=200, batch_size=4, lr=0.3)
    assert history.accuracy[-1] == 1.0


def test_learns_xor_with_mse():
    inputs, labels = xor(4, noise=0)
    model = MLP(2, [4, 1], seed=0)
    history = train(
        model, inputs, labels, epochs=200, batch_size=4, lr=0.1, loss="mse"
    )
    assert history.accuracy[-1] == 1.0


@pytest.mark.slow
@pytest.mark.parametrize("name", ["moons", "circles"])
def test_separates_dataset(name):
    """The v2 'done when' check: over 95% with a 2-16-16-1 network."""
    inputs, labels = DATASETS[name](n=100, seed=0)
    model = MLP(2, [16, 16, 1], seed=0)
    history = train(model, inputs, labels, epochs=100, batch_size=16, lr=0.5)
    assert history.accuracy[-1] > 0.95
    assert history.loss[-1] < history.loss[0]
