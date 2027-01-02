"""SIREN, the digit reader and their endpoints."""

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from autograd_from_scratch.app.digits import DigitReader
from autograd_from_scratch.app.server import create_app
from autograd_from_scratch.app.siren_lab import SirenLab
from autograd_from_scratch.data.images import PICTURES, picture


@pytest.mark.parametrize("name", PICTURES)
def test_pictures_are_valid_images(name):
    image = picture(name)
    assert image.shape == (48, 48)
    assert image.min() >= 0 and image.max() <= 1


def test_siren_redraws_the_target():
    """The second v8 'done when' check."""
    lab = SirenLab("face")
    lab.advance(250)
    state = lab.snapshot()
    assert state["siren"]["error"] < 0.005
    assert state["siren"]["error"] < state["relu"]["error"] / 3


def test_saved_models_read_digits_and_the_cnn_wins():
    """The first v8 'done when' check, from the scores saved after training."""
    reader = DigitReader()
    assert reader.scores["cnn"] > reader.scores["mlp"]
    assert reader.scores["cnn"] > 0.985
    right = 0
    for i in range(30):
        sample = reader.sample(i)
        probabilities = reader.read(sample["pixels"], centre=False)["cnn"]
        right += int(np.argmax(probabilities)) == sample["label"]
    assert right >= 28


def test_api():
    client = TestClient(create_app())
    sample = client.get("/api/digit/sample/0").json()
    body = {"pixels": sample["pixels"], "centre": False}
    result = client.post("/api/digit", json=body).json()
    assert len(result["cnn"]) == 10 and len(result["maps2"]) == 16
    assert client.post("/api/digit", json={"pixels": [0] * 800}).status_code == 400
    assert client.post("/api/siren/step").status_code == 400
    assert client.post("/api/siren/reset", json={"target": "curve"}).json()["step"] == 0
    assert client.post("/api/siren/step").json()["step"] == 25
    assert client.post("/api/siren/reset", json={"target": "custom"}).status_code == 400
