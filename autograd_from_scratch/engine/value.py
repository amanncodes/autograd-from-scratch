"""Scalar autograd: a number that remembers how it was computed."""

import math

_NUMBER = (int, float)


class Value:
    """A single number with a gradient.

    Every operation returns a new Value that keeps a reference to its inputs
    and a small function applying the local chain rule. Calling backward()
    on a result runs those functions from the output back to the inputs.
    """

    def __init__(self, data, parents=(), op="", label=""):
        self.data = float(data)
        self.grad = 0.0
        self.op = op
        self.label = label
        self._parents = parents
        self._backward = lambda: None

    def __repr__(self):
        name = f"{self.label}: " if self.label else ""
        return f"Value({name}data={self.data:.6g}, grad={self.grad:.6g})"

    @property
    def parents(self):
        return self._parents

    @staticmethod
    def _wrap(other):
        """Turn a plain number into a Value. Return None for anything else."""
        if isinstance(other, Value):
            return other
        if isinstance(other, _NUMBER):
            return Value(other)
        return None

    # Core operations

    def __add__(self, other):
        other = self._wrap(other)
        if other is None:
            return NotImplemented
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        if other is None:
            return NotImplemented
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        if not isinstance(exponent, _NUMBER):
            return NotImplemented  # only constant exponents in v1
        if self.data < 0 and not float(exponent).is_integer():
            raise ValueError("negative number to a fractional power is not real")
        out = Value(self.data**exponent, (self,), f"**{exponent:g}")

        def _backward():
            if exponent != 0:
                self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = _backward
        return out

    # Operations built from the core ones

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        other = self._wrap(other)
        if other is None:
            return NotImplemented
        return self + (-other)

    def __truediv__(self, other):
        other = self._wrap(other)
        if other is None:
            return NotImplemented
        return self * other**-1

    # Reflected versions, so that 2 + x, 2 - x, 2 * x and 2 / x work

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return (-self) + other

    def __rtruediv__(self, other):
        return self**-1 * other

    # Functions

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward():
            # The slope at exactly 0 is taken to be 0, as PyTorch does.
            if self.data > 0:
                self.grad += out.grad

        out._backward = _backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        """Natural logarithm. Raises ValueError unless the number is positive."""
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def sigmoid(self):
        x = self.data
        tail = math.exp(-abs(x))
        s = 1.0 / (1.0 + tail) if x >= 0 else tail / (1.0 + tail)
        out = Value(s, (self,), "sigmoid")

        def _backward():
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    def softplus(self):
        """log(1 + e**x), computed without overflow. Its slope is sigmoid(x)."""
        x = self.data
        tail = math.exp(-abs(x))
        out = Value(max(x, 0.0) + math.log1p(tail), (self,), "softplus")

        def _backward():
            sigmoid = 1.0 / (1.0 + tail) if x >= 0 else tail / (1.0 + tail)
            self.grad += sigmoid * out.grad

        out._backward = _backward
        return out

    # Backpropagation

    def topological_order(self):
        """All nodes leading to this one, each listed after its parents.

        Uses an explicit stack so that deep graphs do not hit Python's
        recursion limit.
        """
        order = []
        visited = set()
        stack = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for parent in reversed(node._parents):
                if parent not in visited:
                    stack.append((parent, False))
        return order

    def backward(self):
        """Fill in .grad for every node that this value depends on.

        Gradients on leaves (numbers you created yourself) accumulate across
        calls, as in PyTorch. Gradients on intermediate results are recomputed
        each time, so calling this twice does not count them twice.
        """
        order = self.topological_order()
        for node in order:
            if node._parents:
                node.grad = 0.0
        if self._parents:
            self.grad = 1.0
        else:
            self.grad += 1.0
        for node in reversed(order):
            node._backward()
