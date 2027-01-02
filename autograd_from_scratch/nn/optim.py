"""Optimisers."""


class SGD:
    """Plain gradient descent: w = w - learning_rate * gradient."""

    def __init__(self, parameters, lr=0.1, weight_decay=0.0):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        self.parameters = list(parameters)
        self.lr = lr
        self.weight_decay = weight_decay

    def gradient(self, p):
        """The gradient, plus a pull towards zero if weight decay is on."""
        return p.grad + self.weight_decay * p.data

    def step(self):
        for p in self.parameters:
            p.data = p.data - self.lr * self.gradient(p)

    def zero_grad(self):
        for p in self.parameters:
            p.grad = p.grad * 0.0  # a number or an array


class Momentum(SGD):
    """SGD that keeps some of its previous step, like a rolling ball."""

    def __init__(self, parameters, lr=0.1, beta=0.9, weight_decay=0.0):
        super().__init__(parameters, lr, weight_decay)
        self.beta = beta
        self.velocity = [p.data * 0.0 for p in self.parameters]

    def step(self):
        for i, p in enumerate(self.parameters):
            self.velocity[i] = self.beta * self.velocity[i] + self.gradient(p)
            p.data = p.data - self.lr * self.velocity[i]


class RMSProp(SGD):
    """Scales each step by the recent size of that parameter's gradient."""

    def __init__(self, parameters, lr=0.01, beta=0.99, eps=1e-8, weight_decay=0.0):
        super().__init__(parameters, lr, weight_decay)
        self.beta, self.eps = beta, eps
        self.square = [p.data * 0.0 for p in self.parameters]

    def step(self):
        for i, p in enumerate(self.parameters):
            g = self.gradient(p)
            self.square[i] = self.beta * self.square[i] + (1 - self.beta) * g * g
            p.data = p.data - self.lr * g / (self.square[i] ** 0.5 + self.eps)


class Adam(SGD):
    """Momentum and RMSProp together, corrected for starting at zero."""

    def __init__(
        self, parameters, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0
    ):
        super().__init__(parameters, lr, weight_decay)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.mean = [p.data * 0.0 for p in self.parameters]
        self.square = [p.data * 0.0 for p in self.parameters]
        self.steps = 0

    def step(self):
        self.steps += 1
        for i, p in enumerate(self.parameters):
            g = self.gradient(p)
            self.mean[i] = self.beta1 * self.mean[i] + (1 - self.beta1) * g
            self.square[i] = self.beta2 * self.square[i] + (1 - self.beta2) * g * g
            mean = self.mean[i] / (1 - self.beta1**self.steps)
            square = self.square[i] / (1 - self.beta2**self.steps)
            p.data = p.data - self.lr * mean / (square**0.5 + self.eps)


OPTIMISERS = {"sgd": SGD, "momentum": Momentum, "rmsprop": RMSProp, "adam": Adam}
