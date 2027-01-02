"""The side-by-side lab and the loss landscape."""

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from autograd_from_scratch.app.lab import Lab, LabConfig, RunConfig
from autograd_from_scratch.app.server import create_app
from autograd_from_scratch.viz.landscape import flatten


@pytest.fixture(scope="module")
def trained():
    lab = Lab(LabConfig())
    lab.advance(400)
    return lab


def test_overfitting_shows_and_is_reduced(trained):
    """The v7 'done when' check."""
    plain, regularised = trained.snapshot()["runs"]
    assert plain["val_loss"] > 3 * plain["train_loss"]
    assert regularised["val_loss"] < 0.8 * plain["val_loss"]


def test_landscape_leaves_the_weights_alone(trained):
    before = flatten(trained.runs[0].model.parameters())
    first = trained.landscapes()[0]
    np.testing.assert_array_equal(before, flatten(trained.runs[0].model.parameters()))
    assert np.shape(first["grid"]) == (25, 25)
    assert 0 < first["explained"] <= 1
    assert all(0 <= v <= 1 for point in first["path"] for v in point)


def test_early_stopping_ends_the_run():
    lab = Lab(LabConfig(b=RunConfig(early_stopping=True)))
    lab.advance(400)
    state = lab.snapshot()["runs"][1]
    assert state["stopped_at"] is not None and state["epoch"] < 400
    assert state["val_loss"] == pytest.approx(min(state["history"]["val"]))


def test_lab_api():
    client = TestClient(create_app())
    assert client.post("/api/lab/step").status_code == 400
    assert client.post("/api/lab/reset", json={"neurons": 8}).status_code == 200
    assert client.post("/api/lab/step").json()["runs"][0]["epoch"] == 10
    assert client.get("/api/lab/landscape").status_code == 200
    bad = {"a": {"dropout": 0.9}}
    assert client.post("/api/lab/reset", json=bad).status_code == 422
