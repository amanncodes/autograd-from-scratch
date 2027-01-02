"""Visitors must not see or change each other's work."""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from autograd_from_scratch.app.server import MAX_BODY, create_app
from autograd_from_scratch.app.visitors import Visitors


def test_two_browsers_have_separate_runs():
    app = create_app()
    first, second = TestClient(app), TestClient(app)
    first.post("/api/reset", json={"dataset": "circles"})
    first.post("/api/step", json={})
    second.post("/api/reset", json={})
    assert second.post("/api/step", json={}).json()["epoch"] == 1
    assert first.post("/api/step", json={}).json()["epoch"] == 2


def test_cookie_is_not_readable_by_scripts():
    reply = TestClient(create_app()).post("/api/reset", json={})
    assert "HttpOnly" in reply.headers["set-cookie"]


def test_old_workspaces_are_dropped_and_unknown_ids_are_not_adopted():
    visitors = Visitors(limit=2)
    first, _ = visitors.get(None)
    visitors.get(None)
    visitors.get(None)
    assert len(visitors) == 2
    new_id, state = visitors.get(first)
    assert new_id != first and state["expired"]


def test_forgotten_run_is_reported():
    client = TestClient(create_app())
    client.cookies.set("visitor", "from-before-a-restart")
    assert client.post("/api/step", json={}).status_code == 409
    assert client.post("/api/reset", json={}).status_code == 200
    assert client.post("/api/step", json={}).status_code == 200


def test_health_and_size_limit():
    client = TestClient(create_app())
    assert client.get("/healthz").json() == {"status": "ok"}
    big = {"text": "a" * (MAX_BODY + 1)}
    assert client.post("/api/csv", json=big).status_code == 413
