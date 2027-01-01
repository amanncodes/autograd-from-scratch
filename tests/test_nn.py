"""Network, losses, optimiser and datasets."""

import math

import pytest

from autograd_from_scratch import Value
from autograd_from_scratch.data import DATASETS, xor
from autograd_from_scratch.nn import MLP, SGD, binary_cross_entropy, mse


def test_parameter_count():
    assert len(MLP(2, [16, 16, 1]).parameters()) == 337


def test_same_seed_gives_same_network():
    first, second = MLP(2, [4, 1], seed=7), MLP(2, [4, 1], seed=7)
    assert [p.data for p in first.parameters()] == [
        p.data for p in second.parameters()
    ]


def test_zero_grad():
    model = MLP(2, [3, 1], seed=1)
    model([1.0, -1.0]).backward()
    assert any(p.grad != 0 for p in model.parameters())
    model.zero_grad()
    assert all(p.grad == 0 for p in model.parameters())


def test_wrong_input_size_raises():
    with pytest.raises(ValueError):
        MLP(2, [3, 1])([1.0])


def test_loss_values():
    assert mse([Value(3), Value(1)], [1, 1]).data == 2
    assert binary_cross_entropy([Value(0)], [1]).data == pytest.approx(math.log(2))


def test_bce_is_safe_for_huge_logits():
    z = Value(-1000)
    loss = binary_cross_entropy([z], [1])
    loss.backward()
    assert loss.data == 1000
    assert z.grad == -1


def test_sgd_step():
    w = Value(1.0)
    (w * 4).backward()
    SGD([w], lr=0.1).step()
    assert w.data == pytest.approx(0.6)


@pytest.mark.parametrize("activation", ["tanh", "relu"])
@pytest.mark.parametrize("loss_fn", [mse, binary_cross_entropy])
def test_network_gradients_match_finite_differences(activation, loss_fn):
    model = MLP(2, [3, 3, 1], activation=activation, seed=3)
    inputs, labels = [[0.5, -1.2], [1.1, 0.7]], [1, 0]
    # Move the biases off zero. A silent ReLU layer with zero bias sits exactly
    # on the kink, where finite differences do not match any one-sided slope.
    for i, layer in enumerate(model.layers):
        for neuron in layer.neurons:
            neuron.bias.data = 0.05 * (i + 1)

    def loss():
        return loss_fn([model(x) for x in inputs], labels)

    loss().backward()
    h = 1e-5
    for p in model.parameters():
        original = p.data
        p.data = original + h
        up = loss().data
        p.data = original - h
        down = loss().data
        p.data = original
        assert p.grad == pytest.approx((up - down) / (2 * h), abs=1e-6, rel=0)


def test_xor_truth_table():
    inputs, labels = xor(4, noise=0)
    assert labels == [int(a != b) for a, b in inputs]


@pytest.mark.parametrize("name", DATASETS)
def test_datasets_are_balanced_and_repeatable(name):
    inputs, labels = DATASETS[name](n=40, seed=5)
    assert len(inputs) == len(labels) == 40
    assert sum(labels) == 20
    assert (inputs, labels) == DATASETS[name](n=40, seed=5)
