"""Behaviour of Value and the graph printout."""

import pytest

from autograd_from_scratch import Value
from autograd_from_scratch.viz import format_graph, to_dot


def test_worked_example():
    a, b, c = Value(2), Value(3), Value(1)
    loss = (a * b + c) ** 2
    loss.backward()
    assert loss.data == 49
    assert (a.grad, b.grad, c.grad) == (42, 28, 14)


def test_reused_value_accumulates():
    a = Value(3)
    (a * a + a).backward()
    assert a.grad == 7


def test_numbers_work_on_either_side():
    x = Value(4)
    assert (2 + x).data == 6
    assert (2 - x).data == -2
    assert (2 * x).data == 8
    assert (2 / x).data == 0.5


def test_second_backward_accumulates_only_on_leaves():
    a = Value(2)
    d = a * 3
    loss = d * d
    loss.backward()
    first = a.grad
    loss.backward()
    assert a.grad == 2 * first
    assert d.grad == 12


def test_deep_graph_has_no_recursion_error():
    x = Value(1)
    y = x
    for _ in range(20_000):
        y = y + 1
    y.backward()
    assert x.grad == 1


def test_relu_slope_at_zero_is_zero():
    x = Value(0)
    x.relu().backward()
    assert x.grad == 0


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        Value(-1).log()
    with pytest.raises(ValueError):
        Value(-8) ** 0.5
    with pytest.raises(TypeError):
        Value(1) + "2"
    with pytest.raises(TypeError):
        Value(2) ** Value(3)


def test_printouts_show_every_node():
    a = Value(2, label="a|b")
    out = (a * 3).tanh()
    out.backward()
    assert len(format_graph(out).splitlines()) == 1 + 4
    dot = to_dot(out)
    assert dot.startswith("digraph")
    assert "a\\|b" in dot
