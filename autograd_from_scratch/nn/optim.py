"""Optimisers."""


class SGD:
    """Plain gradient descent: w = w - learning_rate * gradient."""

    def __init__(self, parameters, lr=0.1):
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.parameters = list(parameters)
        self.lr = lr

    def step(self):
        for p in self.parameters:
            p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.parameters:
            p.grad = p.grad * 0.0  # a number or an array
