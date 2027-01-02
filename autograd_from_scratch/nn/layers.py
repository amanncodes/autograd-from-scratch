"""Neurons, layers and the multi-layer perceptron, built only on Value."""

import math
import random

from ..engine import Value

ACTIVATIONS = ("tanh", "relu", "sigmoid", "linear")


class Module:
    """Anything that has trainable parameters."""

    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = p.grad * 0.0  # a number or an array


class Neuron(Module):
    def __init__(self, n_in, activation="tanh", rng=None, limit=1.0):
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        rng = rng or random.Random()
        self.weights = [Value(rng.uniform(-limit, limit)) for _ in range(n_in)]
        self.bias = Value(0.0)
        self.activation = activation

    def __call__(self, inputs):
        if len(inputs) != len(self.weights):
            raise ValueError(
                f"expected {len(self.weights)} inputs, got {len(inputs)}"
            )
        total = self.bias
        for w, x in zip(self.weights, inputs):
            total = total + w * x
        if self.activation == "linear":
            return total
        return getattr(total, self.activation)()

    def parameters(self):
        return self.weights + [self.bias]


class Layer(Module):
    def __init__(self, n_in, n_out, activation="tanh", rng=None):
        rng = rng or random.Random()
        # Starting weight range: He for ReLU, Xavier otherwise.
        fan = n_in if activation == "relu" else n_in + n_out
        limit = math.sqrt(6.0 / fan)
        self.neurons = [
            Neuron(n_in, activation, rng, limit) for _ in range(n_out)
        ]

    def __call__(self, inputs):
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP(Module):
    """MLP(2, [16, 16, 1]) is a 2-16-16-1 network.

    Hidden layers use the chosen activation. The last layer is linear, so a
    single output is a logit. With one output, calling the network returns a
    Value; with several, a list of Values.
    """

    def __init__(self, n_in, sizes, activation="tanh", seed=None):
        rng = random.Random(seed)
        widths = [n_in] + list(sizes)
        self.layers = [
            Layer(
                widths[i],
                widths[i + 1],
                activation if i < len(sizes) - 1 else "linear",
                rng,
            )
            for i in range(len(sizes))
        ]

    def __call__(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs[0] if len(inputs) == 1 else inputs

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
