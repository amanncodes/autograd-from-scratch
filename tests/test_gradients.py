"""Check gradients against finite differences and against PyTorch."""

import pytest

from autograd_from_scratch import Value

H = 1e-5
TOL = 1e-6


def _exp(x):
    return x.exp()


def _log(x):
    return x.log()


def _tanh(x):
    return x.tanh()


def _relu(x):
    return x.relu()


def _softplus(x):
    # torch tensors have no .softplus() method
    if isinstance(x, Value):
        return x.softplus()
    return x.exp().log1p()


# Each function works on both Values and torch tensors.
CASES = {
    "add": (lambda a, b: a + b, [1.5, -2.0]),
    "radd": (lambda a: 3.0 + a, [1.5]),
    "mul": (lambda a, b: a * b, [1.5, -2.0]),
    "rmul": (lambda a: 3.0 * a, [1.5]),
    "neg": (lambda a: -a, [0.7]),
    "sub": (lambda a, b: a - b, [1.5, -2.0]),
    "rsub": (lambda a: 3.0 - a, [1.5]),
    "div": (lambda a, b: a / b, [1.5, -2.0]),
    "rdiv": (lambda a: 3.0 / a, [1.5]),
    "pow_int": (lambda a: a**3, [-1.3]),
    "pow_negative": (lambda a: a**-2, [1.7]),
    "pow_fraction": (lambda a: a**0.5, [2.5]),
    "tanh": (_tanh, [0.8]),
    "relu_positive": (_relu, [0.8]),
    "relu_negative": (_relu, [-0.8]),
    "exp": (_exp, [1.2]),
    "log": (_log, [2.3]),
    "softplus": (_softplus, [0.8]),
    "softplus_zero": (_softplus, [0.0]),
    "softplus_negative": (_softplus, [-3.0]),
    "reused": (lambda a: a * a + a, [1.4]),
    "neuron": (
        lambda x1, x2, w1, w2, b: _tanh(x1 * w1 + x2 * w2 + b),
        [2.0, 0.5, -0.6, 1.1, 0.3],
    ),
    "mixed": (
        lambda a, b, c: _log(_exp(a * b) + c**2) / (_tanh(c) + 2.0)
        - _relu(a - b) * c,
        [0.9, -0.4, 1.3],
    ),
}


def _analytic(fn, inputs):
    values = [Value(x) for x in inputs]
    out = fn(*values)
    out.backward()
    return out.data, [v.grad for v in values]


def _numeric(fn, inputs, i):
    up, down = list(inputs), list(inputs)
    up[i] += H
    down[i] -= H
    f_up = fn(*map(Value, up)).data
    f_down = fn(*map(Value, down)).data
    return (f_up - f_down) / (2 * H)


@pytest.mark.parametrize("name", CASES)
def test_matches_finite_differences(name):
    fn, inputs = CASES[name]
    _, grads = _analytic(fn, inputs)
    for i, grad in enumerate(grads):
        assert grad == pytest.approx(_numeric(fn, inputs, i), abs=TOL, rel=0)


@pytest.mark.parametrize("name", CASES)
def test_matches_pytorch(name):
    torch = pytest.importorskip("torch")
    fn, inputs = CASES[name]
    data, grads = _analytic(fn, inputs)

    tensors = [
        torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in inputs
    ]
    out = fn(*tensors)
    out.backward()

    assert data == pytest.approx(out.item(), abs=TOL, rel=0)
    for grad, tensor in zip(grads, tensors):
        assert grad == pytest.approx(tensor.grad.item(), abs=TOL, rel=0)
