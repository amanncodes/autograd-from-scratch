"""The playground: fast predictions, the training session and the HTTP API."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("numpy")

from fastapi.testclient import TestClient

from autograd_from_scratch.app.server import create_app
from autograd_from_scratch.app.session import MAX_POINTS, Session
from autograd_from_scratch.nn import MLP, TensorMLP
from autograd_from_scratch.viz.boundary import copy_weights, logits, probability_grid


@pytest.fixture
def client():
    return TestClient(create_app())


@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_numpy_predictions_match_the_engine(activation):
    tensor_model = TensorMLP(2, [5, 4, 1], activation=activation, seed=2)
    model = MLP(2, [5, 4, 1], activation=activation, seed=2)
    inputs = [[0.3, -0.7], [1.5, 2.0], [-1.0, 0.1]]
    expected = [model(x).data for x in inputs]
    assert logits(copy_weights(model), inputs) == pytest.approx(expected)
    assert logits(copy_weights(tensor_model), inputs) == pytest.approx(expected)


def test_grid_shape_and_range():
    grid = probability_grid(copy_weights(MLP(2, [3, 1], seed=0)), (-1, 1, -1, 1), 10)
    assert grid.shape == (10, 10)
    assert ((grid >= 0) & (grid <= 1)).all()


def test_step_lowers_loss():
    session = Session()
    before = session.snapshot()["loss"]
    for _ in range(3):
        session.step()
    after = session.snapshot()
    assert after["epoch"] == 3
    assert after["loss"] < before


def test_fixed_seed_repeats_a_run():
    first, second = Session(seed=4), Session(seed=4)
    first.step()
    second.step()
    assert first.snapshot() == second.snapshot()


def test_added_points_are_trained_on():
    session = Session()
    session.add_point(0.0, 0.0, 1)
    session.step()
    assert len(session.order) == 101
    assert session.snapshot()["points"][-1] == [0.0, 0.0, 1]


def test_point_limit():
    session = Session()
    for _ in range(MAX_POINTS - 100):
        session.add_point(0.0, 0.0, 0)
    with pytest.raises(ValueError):
        session.add_point(0.0, 0.0, 0)


def test_page_and_static_files_load(client):
    for path in ["/", "/static/app.js", "/static/style.css"]:
        assert client.get(path).status_code == 200


def test_api_round_trip(client):
    start = client.post("/api/reset", json={"dataset": "xor", "neurons": 4})
    assert start.json()["epoch"] == 0
    assert client.post("/api/step", json={}).json()["epoch"] == 1
    added = client.post("/api/point", json={"x": 0, "y": 0, "label": 1}).json()
    assert len(added["points"]) == 101


@pytest.mark.parametrize(
    "path, body",
    [
        ("/api/reset", {"neurons": 500}),
        ("/api/reset", {"dataset": "spirals"}),
        ("/api/step", {"lr": -1}),
        ("/api/point", {"x": 0, "y": 0, "label": 2}),
    ],
)
def test_bad_input_is_rejected(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_divergence_is_reported(client, monkeypatch):
    def blow_up(self):
        from autograd_from_scratch.app.session import Diverged

        raise Diverged

    monkeypatch.setattr(Session, "step", blow_up)
    response = client.post("/api/step", json={})
    assert response.status_code == 409
    assert "diverged" in response.json()["detail"]
