"""The multi-layer perceptron on Tensors: one matrix multiply per layer."""

import numpy as np

from ..engine.tensor import Tensor
from .layers import MLP, Module


class Dense(Module):
    def __init__(self, weight, bias, activation):
        self.weight = Tensor(weight)  # shape (n_in, n_out)
        self.bias = Tensor(bias)  # shape (n_out,)
        self.activation = activation

    def __call__(self, inputs):
        total = inputs @ self.weight + self.bias
        if self.activation == "linear":
            return total
        return getattr(total, self.activation)()

    def parameters(self):
        return [self.weight, self.bias]


class TensorMLP(Module):
    """Like MLP, but takes a whole batch of rows and returns (rows, outputs).

    The starting weights are copied from an MLP built with the same arguments,
    so the two engines can be compared number for number.
    """

    def __init__(self, n_in, sizes, activation="tanh", seed=None, dropout=0.0):
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be at least 0 and below 1")
        # Dropout applies only while training is True.
        self.dropout, self.training = dropout, False
        self.rng = np.random.default_rng(seed)
        scalar = MLP(n_in, sizes, activation, seed)
        self.layers = [
            Dense(
                [[n.weights[i].data for n in layer.neurons]
                 for i in range(len(layer.neurons[0].weights))],
                [n.bias.data for n in layer.neurons],
                layer.neurons[0].activation,
            )
            for layer in scalar.layers
        ]

    def __call__(self, inputs):
        if not isinstance(inputs, Tensor):
            inputs = Tensor(inputs)
        for i, layer in enumerate(self.layers):
            inputs = layer(inputs)
            if self.training and self.dropout and i < len(self.layers) - 1:
                # Scale the survivors up, so nothing changes at prediction time.
                keep = self.rng.random(inputs.shape) >= self.dropout
                inputs = inputs * (keep / (1.0 - self.dropout))
        return inputs

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
