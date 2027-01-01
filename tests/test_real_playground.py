"""Real datasets and CSV upload through the API."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from fastapi.testclient import TestClient

from autograd_from_scratch.app.server import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


@pytest.mark.parametrize("view", ["pca", "pair", "all"])
def test_each_view_trains(client, view):
    start = client.post("/api/reset", json={"dataset": "iris", "view": view}).json()
    after = client.post("/api/step", json={"lr": 0.1}).json()
    assert after["epoch"] == 1
    assert after["loss"] < start["loss"]
    assert (after["grid"] is None) == (view == "all")
    assert len(after["matrix"]) == 3
    assert sum(map(sum, after["matrix"])) == after["split"]["val"]


def test_test_score_and_no_added_points(client):
    client.post("/api/reset", json={"dataset": "iris"})
    assert client.post("/api/test").json()["rows"] == 30
    point = {"x": 0, "y": 0, "label": 1}
    assert client.post("/api/point", json=point).status_code == 400


def test_toy_data_has_no_test_rows(client):
    assert client.post("/api/test").status_code == 400


def test_csv_upload(client):
    assert client.post("/api/reset", json={"dataset": "csv"}).status_code == 400
    rows = "".join(f"{i},{i % 3},{'hi' if i > 14 else 'lo'}\n" for i in range(30))
    upload = client.post("/api/csv", json={"text": "size,mod,level\n" + rows})
    assert upload.json()["columns"] == ["size", "mod", "level"]
    run = client.post("/api/reset", json={"dataset": "csv", "target": "level"})
    assert run.json()["classes"] == ["hi", "lo"]


def test_bad_feature_choice_is_rejected(client):
    body = {"dataset": "iris", "view": "pair", "x_feature": 1, "y_feature": 1}
    assert client.post("/api/reset", json=body).status_code == 400
