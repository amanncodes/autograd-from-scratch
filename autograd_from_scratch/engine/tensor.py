"""Tensor autograd: the same idea as Value, with a NumPy array at every node."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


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
    """An array of floats with a gradient of the same shape.

    A node's backward function is given the gradient rather than reaching for
    its own output. Otherwise every node would refer to itself, and large
    arrays would stay in memory until Python's cycle collector ran.
    """

    # Makes "ndarray + Tensor" call Tensor.__radd__ instead of NumPy's own add.
    __array_ufunc__ = None

    def __init__(self, data, parents=(), op=""):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.op = op
        self._parents = parents
        self._backward = lambda grad: None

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

        def _backward(grad):
            self._add_grad(grad)
            other._add_grad(grad)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward(grad):
            self._add_grad(grad * other.data)
            other._add_grad(grad * self.data)

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        if not isinstance(exponent, (int, float)):
            return NotImplemented
        out = Tensor(self.data**exponent, (self,), f"**{exponent:g}")

        def _backward(grad):
            if exponent != 0:
                self._add_grad(grad * exponent * self.data ** (exponent - 1))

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

        def _backward(grad):
            self._add_grad(grad @ other.data.T)
            other._add_grad(self.data.T @ grad)

        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward(grad):
            grad = grad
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

        def _backward(grad):
            self._add_grad(grad.reshape(self.shape))

        out._backward = _backward
        return out

    # Images, shaped (batch, channels, height, width)

    def conv2d(self, weight, bias=None, padding=0):
        """Slide each filter over the image (stride 1).

        weight is (filters, channels, k, k) and bias is (filters,).
        """
        weight = self._wrap(weight)
        bias = None if bias is None else self._wrap(bias)
        if self.data.ndim != 4 or weight.data.ndim != 4:
            raise ValueError("conv2d needs 4D images and 4D filters")
        if self.shape[1] != weight.shape[1]:
            raise ValueError("filters and images differ in channel count")
        k, pad = weight.shape[2], padding
        padded = np.pad(self.data, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        # (batch, channels, out_h, out_w, k, k): a view, not a copy
        windows = sliding_window_view(padded, (k, k), axis=(2, 3))
        result = np.tensordot(windows, weight.data, axes=([1, 4, 5], [1, 2, 3]))
        result = result.transpose(0, 3, 1, 2)
        if bias is not None:
            result = result + bias.data[None, :, None, None]
        parents = (self, weight) if bias is None else (self, weight, bias)
        out = Tensor(result, parents, "conv2d")

        def _backward(grad):
            g = grad
            weight._add_grad(np.tensordot(g, windows, axes=([0, 2, 3], [0, 2, 3])))
            if bias is not None:
                bias._add_grad(g.sum(axis=(0, 2, 3)))
            back = np.zeros_like(padded)
            rows, cols = g.shape[2], g.shape[3]
            for i in range(k):
                for j in range(k):
                    part = np.tensordot(g, weight.data[:, :, i, j], axes=([1], [0]))
                    back[:, :, i : i + rows, j : j + cols] += part.transpose(0, 3, 1, 2)
            height, width = self.shape[2], self.shape[3]
            self._add_grad(back[:, :, pad : pad + height, pad : pad + width])

        out._backward = _backward
        return out

    def max_pool2d(self, size=2):
        """Keep the largest value in each size x size block."""
        n, c, h, w = self.shape
        if h % size or w % size:
            raise ValueError("image sides must divide by the pool size")
        rows, cols = h // size, w // size
        blocks = self.data.reshape(n, c, rows, size, cols, size)
        blocks = blocks.transpose(0, 1, 2, 4, 3, 5).reshape(n, c, rows, cols, -1)
        best = blocks.argmax(axis=-1)[..., None]
        out = Tensor(np.take_along_axis(blocks, best, -1)[..., 0], (self,), "max_pool")

        def _backward(grad):
            # Only the value that won each block affects the result.
            back = np.zeros_like(blocks)
            np.put_along_axis(back, best, grad[..., None], -1)
            back = back.reshape(n, c, rows, cols, size, size)
            self._add_grad(back.transpose(0, 1, 2, 4, 3, 5).reshape(self.shape))

        out._backward = _backward
        return out

    # Functions

    def sin(self):
        return self._unary(np.sin(self.data), lambda: np.cos(self.data), "sin")

    def _unary(self, data, slope, op):
        out = Tensor(data, (self,), op)

        def _backward(grad):
            self._add_grad(grad * slope())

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
        log_probs = shifted - log_total
        out = Tensor(log_probs, (self,), "log_softmax")

        def _backward(grad):
            total = grad.sum(axis=axis, keepdims=True)
            self._add_grad(grad - np.exp(log_probs) * total)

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
            node._backward(node.grad)
