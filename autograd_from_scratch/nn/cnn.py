"""A small convolutional network for 28x28 images."""

import numpy as np

from ..engine.tensor import Tensor
from .layers import Module


class Conv2D(Module):
    def __init__(self, channels, filters, size, rng):
        limit = np.sqrt(6.0 / (channels * size * size))  # He initialisation
        self.weight = Tensor(rng.uniform(-limit, limit, (filters, channels, size, size)))
        self.bias = Tensor(np.zeros(filters))
        self.padding = size // 2  # keeps the image the same size

    def __call__(self, images):
        return images.conv2d(self.weight, self.bias, self.padding)

    def parameters(self):
        return [self.weight, self.bias]


class CNN(Module):
    """conv(8, 5x5) -> pool -> conv(16, 3x3) -> pool -> 64 -> 10."""

    def __init__(self, seed=0, classes=10):
        rng = np.random.default_rng(seed)
        self.conv1 = Conv2D(1, 8, 5, rng)
        self.conv2 = Conv2D(8, 16, 3, rng)

        def dense(n_in, n_out):
            limit = np.sqrt(6.0 / n_in)
            return Tensor(rng.uniform(-limit, limit, (n_in, n_out))), Tensor(np.zeros(n_out))

        self.w1, self.b1 = dense(16 * 7 * 7, 64)
        self.w2, self.b2 = dense(64, classes)

    def __call__(self, images, keep=None):
        """images is (batch, 1, 28, 28). Pass a list as keep to collect the
        feature maps after each convolution."""
        if not isinstance(images, Tensor):
            images = Tensor(images)
        first = self.conv1(images).relu()
        second = self.conv2(first.max_pool2d()).relu()
        if keep is not None:
            keep.extend([first.data, second.data])
        flat = second.max_pool2d().reshape(images.shape[0], -1)
        return (flat @ self.w1 + self.b1).relu() @ self.w2 + self.b2

    def parameters(self):
        return [*self.conv1.parameters(), *self.conv2.parameters(),
                self.w1, self.b1, self.w2, self.b2]
