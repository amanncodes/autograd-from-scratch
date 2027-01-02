"""SIREN: layers that use sine (Sitzmann et al., 2020).

Maps a position such as (x, y) to a value such as a brightness. Sine can bend
quickly, so fine detail is learned far more easily than with ReLU.
"""

import numpy as np

from ..engine.tensor import Tensor
from .layers import Module


class SIREN(Module):
    def __init__(self, n_in, hidden=64, layers=3, n_out=1, omega=30.0, seed=0):
        rng = np.random.default_rng(seed)
        self.omega = omega
        self.weights, self.biases = [], []
        widths = [n_in] + [hidden] * layers + [n_out]
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            # The paper's special initialisation keeps every sine well spread.
            limit = 1.0 / a if i == 0 else np.sqrt(6.0 / a) / omega
            self.weights.append(Tensor(rng.uniform(-limit, limit, (a, b))))
            self.biases.append(Tensor(rng.uniform(-1.0 / a, 1.0 / a, b)))

    def __call__(self, inputs):
        if not isinstance(inputs, Tensor):
            inputs = Tensor(inputs)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            inputs = ((inputs @ weight + bias) * self.omega).sin()
        return inputs @ self.weights[-1] + self.biases[-1]

    def parameters(self):
        return [*self.weights, *self.biases]
