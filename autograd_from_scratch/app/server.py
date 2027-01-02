"""FastAPI server for the playground.

It keeps a single run in memory, so it is meant for one person on their own
computer. Two browser tabs would share that run.
"""

import csv
import threading
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..data import real
from ..viz import xray
from .digits import DigitReader
from .lab import Lab, LabConfig
from .real_session import RealSession
from .session import Diverged, Session
from .siren_lab import SirenLab

STATIC = Path(__file__).parent / "static"


class Rates(BaseModel):
    """Settings that can change in the middle of a run."""

    lr: float = Field(0.3, gt=0, le=3)
    batch_size: int = Field(16, ge=1, le=128)


class Config(Rates):
    """Settings that start a new run."""

    dataset: Literal[
        "xor", "moons", "circles", "iris", "wine", "breast_cancer", "digits", "csv"
    ] = "moons"
    view: Literal["pair", "pca", "all"] = "pca"
    x_feature: int = Field(0, ge=0, lt=real.MAX_COLUMNS)
    y_feature: int = Field(1, ge=0, lt=real.MAX_COLUMNS)
    target: Optional[str] = None
    layers: int = Field(2, ge=1, le=8)
    neurons: int = Field(8, ge=1, le=64)
    activation: Literal["tanh", "relu", "sigmoid"] = "tanh"
    noise: float = Field(0.1, ge=0, le=0.5)
    seed: int = Field(0, ge=0, le=1_000_000)


class Look(BaseModel):
    layer: int = Field(0, ge=0, le=8)


class Drawing(BaseModel):
    pixels: list[float] = Field(min_length=784, max_length=78_400)
    centre: bool = True


class Redraw(BaseModel):
    target: Literal["face", "rings", "checks", "curve", "custom"] = "face"
    pixels: Optional[list[float]] = Field(None, max_length=2304)


class Upload(BaseModel):
    text: str = Field(min_length=1, max_length=2_000_000)


def build(config, csv_text):
    """Make the right kind of session for a Config."""
    options = config.model_dump()
    name, view = options.pop("dataset"), options.pop("view")
    x, y = options.pop("x_feature"), options.pop("y_feature")
    target = options.pop("target")
    if name in ("xor", "moons", "circles"):
        return Session(dataset=name, **options)
    options.pop("noise")
    if name == "csv":
        if csv_text is None or target is None:
            raise ValueError("upload a CSV file and choose a target column")
        data = real.from_csv(csv_text, target)
    else:
        data = real.load(name)
    return RealSession(data, view, x, y, **options)


class Point(BaseModel):
    x: float = Field(ge=-10, le=10)
    y: float = Field(ge=-10, le=10)
    label: Literal[0, 1]


def create_app():
    app = FastAPI(title="autograd-from-scratch playground")
    lock = threading.Lock()
    state = {"session": Session(), "csv": None, "lab": None, "digits": None, "siren": None}
    diverged = "Training diverged. Lower the learning rate and press Reset."

    def snapshot():
        try:
            return state["session"].snapshot()
        except Diverged:
            raise HTTPException(409, diverged) from None

    @app.post("/api/reset")
    def reset(config: Config):
        with lock:
            try:
                state["session"] = build(config, state["csv"])
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            return snapshot()

    @app.post("/api/step")
    def step(rates: Rates):
        with lock:
            session = state["session"]
            session.lr, session.batch_size = rates.lr, rates.batch_size
            try:
                session.advance()
            except Diverged:
                raise HTTPException(409, diverged) from None
            return snapshot()

    @app.post("/api/point")
    def point(new: Point):
        with lock:
            if not isinstance(state["session"], Session):
                raise HTTPException(400, "Points can be added to 2D toy data only.")
            try:
                state["session"].add_point(new.x, new.y, new.label)
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            return snapshot()

    @app.post("/api/csv")
    def upload(file: Upload):
        with lock:
            try:
                columns = real.csv_columns(file.text)
            except (ValueError, csv.Error) as error:
                raise HTTPException(400, str(error)) from None
            state["csv"] = file.text
            return {"columns": columns}

    @app.post("/api/test")
    def test():
        with lock:
            session = state["session"]
            if not isinstance(session, RealSession):
                raise HTTPException(400, "Only real datasets have test rows.")
            try:
                return session.test_score()
            except Diverged:
                raise HTTPException(409, diverged) from None

    @app.post("/api/xray")
    def look(request: Look):
        with lock:
            if state["session"].diverged:
                raise HTTPException(409, diverged)
            return xray.inspect(state["session"], request.layer)

    @app.get("/api/graph/{name}")
    def graph(name: Literal["sum", "neuron", "chain"]):
        return xray.example_graph(name)

    @app.post("/api/lab/reset")
    def lab_reset(config: LabConfig):
        with lock:
            state["lab"] = Lab(config)
            return state["lab"].snapshot()

    @app.post("/api/lab/step")
    def lab_step():
        with lock:
            if state["lab"] is None:
                raise HTTPException(400, "Start the lab first.")
            state["lab"].advance()
            return state["lab"].snapshot()

    @app.get("/api/lab/landscape")
    def lab_landscape():
        with lock:
            if state["lab"] is None:
                raise HTTPException(400, "Start the lab first.")
            return state["lab"].landscapes()

    def reader():
        if state["digits"] is None:
            state["digits"] = DigitReader()
        return state["digits"]

    @app.post("/api/digit")
    def read_digit(drawing: Drawing):
        if int(len(drawing.pixels) ** 0.5) ** 2 != len(drawing.pixels):
            raise HTTPException(400, "The drawing must be square.")
        with lock:
            return reader().read(drawing.pixels, drawing.centre)

    @app.get("/api/digit/sample/{index}")
    def sample_digit(index: int):
        with lock:
            return reader().sample(index)

    @app.post("/api/siren/reset")
    def siren_reset(request: Redraw):
        with lock:
            try:
                state["siren"] = SirenLab(request.target, request.pixels)
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            return state["siren"].snapshot()

    @app.post("/api/siren/step")
    def siren_step():
        with lock:
            if state["siren"] is None:
                raise HTTPException(400, "Choose a picture first.")
            state["siren"].advance()
            return state["siren"].snapshot()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
