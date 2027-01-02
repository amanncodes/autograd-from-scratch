"""Sigmoid, the views inside the network and the slow-learning effect."""

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from fastapi.testclient import TestClient

from autograd_from_scratch import Tensor, Value
from autograd_from_scratch.app.server import create_app
from autograd_from_scratch.app.session import Session
from autograd_from_scratch.nn import MLP, TensorMLP
from autograd_from_scratch.viz import xray
from autograd_from_scratch.viz.boundary import copy_weights


@pytest.mark.parametrize("x", [-800.0, -2.0, 0.0, 1.5, 800.0])
def test_sigmoid_matches_pytorch(x):
    torch = pytest.importorskip("torch")
    reference = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    torch.sigmoid(reference).backward()
    for kind in (Value, Tensor):
        a = kind(x)
        a.sigmoid().backward()
        assert float(a.grad) == pytest.approx(reference.grad.item(), abs=1e-12)


def test_layer_outputs_match_the_model():
    inputs = [[0.3, -0.7], [1.0, 2.0]]
    scalar = MLP(2, [4, 1], activation="sigmoid", seed=0)
    model = TensorMLP(2, [4, 1], activation="sigmoid", seed=0)
    out = xray.layer_outputs(copy_weights(model), inputs)[-1][:, 0]
    assert out == pytest.approx([scalar(x).data for x in inputs])


def test_deep_sigmoid_gradients_vanish_towards_the_input():
    """The v6 'done when' effect, in numbers."""
    session = Session(dataset="circles", layers=6, neurons=8, activation="sigmoid")
    grads = xray.inspect(session)["mean_gradient"]
    assert grads[-1] > 100 * grads[0]
    shallow = Session(dataset="circles", layers=2, neurons=8, activation="tanh")
    grads = xray.inspect(shallow)["mean_gradient"]
    assert grads[-1] < 20 * grads[0]


def test_inspect_shapes():
    result = xray.inspect(Session(layers=2, neurons=5), layer=1)
    assert result["sizes"] == [2, 5, 5, 1]
    assert np.shape(result["maps"]) == (5, xray.MAP_SIZE, xray.MAP_SIZE)
    assert len(result["hidden"]["points"]) == 100
    assert sum(result["histogram"]) == 25


def test_example_graph_matches_worked_example():
    nodes = xray.example_graph("sum")["nodes"]
    grads = {n["label"]: n["grad"] for n in nodes}
    assert (grads["a"], grads["b"]) == (42, 28)


def test_api():
    client = TestClient(create_app())
    assert client.post("/api/xray", json={"layer": 8}).json()["layer"] == 2
    for name in ("sum", "neuron", "chain"):
        assert client.get(f"/api/graph/{name}").status_code == 200
    assert client.get("/api/graph/other").status_code == 422
    client.post("/api/reset", json={"dataset": "digits", "view": "all"})
    result = client.post("/api/xray", json={}).json()
    assert result["maps"] is None and result["sizes"][0] == 64
