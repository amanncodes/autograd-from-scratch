"""Tensor autograd: the same idea as Value, with a NumPy array at every node."""

import numpy as np


def unbroadcast(grad, shape):
    """Sum a gradient back down to the shape of the input it belongs to.

    When NumPy stretches an input to fit an operation, each element is used
    several times, so it receives the sum of all those contributions.
    """
    while grad.ndim > len(shape):  # axes NumPy added at the front
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1:  # axes NumPy stretched
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """An array of floats with a gradient of the same shape."""

    # Makes "ndarray + Tensor" call Tensor.__radd__ instead of NumPy's own add.
    __array_ufunc__ = None

    def __init__(self, data, parents=(), op=""):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.op = op
        self._parents = parents
        self._backward = lambda: None

    def __repr__(self):
        return f"Tensor(shape={self.shape}, data={self.data})"

    @property
    def shape(self):
        return self.data.shape

    @property
    def parents(self):
        return self._parents

    @staticmethod
    def _wrap(other):
        return other if isinstance(other, Tensor) else Tensor(other)

    def _add_grad(self, grad):
        # Not "+=": that could change an array another node still refers to.
        self.grad = self.grad + unbroadcast(grad, self.shape)

    # Arithmetic, element by element, with broadcasting

    def __add__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self._add_grad(out.grad)
            other._add_grad(out.grad)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self._add_grad(out.grad * other.data)
            other._add_grad(out.grad * self.data)

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        if not isinstance(exponent, (int, float)):
            return NotImplemented
        out = Tensor(self.data**exponent, (self,), f"**{exponent:g}")

        def _backward():
            if exponent != 0:
                self._add_grad(out.grad * exponent * self.data ** (exponent - 1))

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __truediv__(self, other):
        return self * self._wrap(other) ** -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return (-self) + other

    def __rtruediv__(self, other):
        return self**-1 * other

    # Matrix multiply and shapes

    def __matmul__(self, other):
        other = self._wrap(other)
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("@ needs two 2D tensors")
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            self._add_grad(out.grad @ other.data.T)
            other._add_grad(self.data.T @ out.grad)

        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            self._add_grad(np.broadcast_to(grad, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis=axis, keepdims=keepdims)
        return total * (total.data.size / self.data.size)

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")

        def _backward():
            self._add_grad(out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    # Functions

    def _unary(self, data, slope, op):
        out = Tensor(data, (self,), op)

        def _backward():
            self._add_grad(out.grad * slope())

        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        return self._unary(t, lambda: 1.0 - t * t, "tanh")

    def relu(self):
        return self._unary(
            np.maximum(self.data, 0.0), lambda: self.data > 0, "relu"
        )

    def exp(self):
        e = np.exp(self.data)
        return self._unary(e, lambda: e, "exp")

    def log(self):
        return self._unary(np.log(self.data), lambda: 1.0 / self.data, "log")

    def sigmoid(self):
        s = np.exp(-np.logaddexp(0.0, -self.data))
        return self._unary(s, lambda: s * (1.0 - s), "sigmoid")

    def softplus(self):
        """log(1 + e**x) without overflow. Its slope is sigmoid(x)."""
        return self._unary(
            np.logaddexp(0.0, self.data),
            lambda: np.exp(-np.logaddexp(0.0, -self.data)),
            "softplus",
        )

    def log_softmax(self, axis=-1):
        """log of the softmax, computed without overflow or log(0)."""
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        log_total = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
        out = Tensor(shifted - log_total, (self,), "log_softmax")

        def _backward():
            total = out.grad.sum(axis=axis, keepdims=True)
            self._add_grad(out.grad - np.exp(out.data) * total)

        out._backward = _backward
        return out

    # Backpropagation

    def topological_order(self):
        """All nodes leading to this one, each listed after its parents."""
        order, visited, stack = [], set(), [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p in reversed(node._parents))
        return order

    def backward(self):
        """Fill in .grad. The output must hold exactly one number."""
        if self.data.size != 1:
            raise ValueError("backward() needs a single number, such as a loss")
        order = self.topological_order()
        for node in order:
            if node._parents:
                node.grad = np.zeros_like(node.data)
        if self._parents:
            self.grad = np.ones_like(self.data)
        else:
            self.grad = self.grad + 1.0
        for node in reversed(order):
            node._backward()
