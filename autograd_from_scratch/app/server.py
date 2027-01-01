"""FastAPI server for the playground.

It keeps a single run in memory, so it is meant for one person on their own
computer. Two browser tabs would share that run.
"""

import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .session import Diverged, Session

STATIC = Path(__file__).parent / "static"


class Rates(BaseModel):
    """Settings that can change in the middle of a run."""

    lr: float = Field(0.3, gt=0, le=3)
    batch_size: int = Field(16, ge=1, le=128)


class Config(Rates):
    """Settings that start a new run."""

    dataset: Literal["xor", "moons", "circles"] = "moons"
    layers: int = Field(2, ge=1, le=3)
    neurons: int = Field(8, ge=1, le=16)
    activation: Literal["tanh", "relu"] = "tanh"
    noise: float = Field(0.1, ge=0, le=0.5)
    seed: int = Field(0, ge=0, le=1_000_000)


class Point(BaseModel):
    x: float = Field(ge=-10, le=10)
    y: float = Field(ge=-10, le=10)
    label: Literal[0, 1]


def create_app():
    app = FastAPI(title="autograd-from-scratch playground")
    lock = threading.Lock()
    state = {"session": Session()}
    diverged = "Training diverged. Lower the learning rate and press Reset."

    def snapshot():
        try:
            return state["session"].snapshot()
        except Diverged:
            raise HTTPException(409, diverged) from None

    @app.post("/api/reset")
    def reset(config: Config):
        with lock:
            state["session"] = Session(**config.model_dump())
            return snapshot()

    @app.post("/api/step")
    def step(rates: Rates):
        with lock:
            session = state["session"]
            session.lr, session.batch_size = rates.lr, rates.batch_size
            try:
                session.step()
            except Diverged:
                raise HTTPException(409, diverged) from None
            return snapshot()

    @app.post("/api/point")
    def point(new: Point):
        with lock:
            try:
                state["session"].add_point(new.x, new.y, new.label)
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            return snapshot()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
