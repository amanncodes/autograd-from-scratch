"""FastAPI server for the playground.

Every browser gets its own workspace, held in memory. Run it with a single
worker process, because workers do not share memory.
"""

import csv
import threading
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..data import real
from ..viz import xray
from .digits import DigitReader
from .lab import Lab, LabConfig
from .real_session import RealSession
from .session import Diverged, Session
from .siren_lab import SirenLab
from .visitors import COOKIE, Visitors

STATIC = Path(__file__).parent / "static"
MAX_BODY = 5_000_000  # bytes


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
    visitors = Visitors()
    shared = {"digits": None}  # the trained models are the same for everyone
    digits_lock = threading.Lock()
    diverged = "Training diverged. Lower the learning rate and press Reset."

    def visitor(request: Request, response: Response):
        visitor_id, state = visitors.get(request.cookies.get(COOKIE))
        response.set_cookie(
            COOKIE, visitor_id, max_age=86_400, httponly=True, samesite="lax"
        )
        return state

    def current(state):
        """The run in progress, unless the server has forgotten it."""
        if state["expired"]:
            raise HTTPException(409, "The server restarted. Press Start over.")
        return state["session"]

    @app.middleware("http")
    async def limit_size(request: Request, call_next):
        length = request.headers.get("content-length", "0")
        if not length.isdigit() or int(length) > MAX_BODY:
            return JSONResponse({"detail": "That upload is too large."}, 413)
        return await call_next(request)

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    def snapshot(state):
        try:
            return state["session"].snapshot()
        except Diverged:
            raise HTTPException(409, diverged) from None

    @app.post("/api/reset")
    def reset(config: Config, state=Depends(visitor)):
        with state["lock"]:
            try:
                state["session"] = build(config, state["csv"])
                state["expired"] = False
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            return snapshot(state)

    @app.post("/api/step")
    def step(rates: Rates, state=Depends(visitor)):
        with state["lock"]:
            session = current(state)
            session.lr, session.batch_size = rates.lr, rates.batch_size
            try:
                session.advance()
            except Diverged:
                raise HTTPException(409, diverged) from None
            return snapshot(state)

    @app.post("/api/point")
    def point(new: Point, state=Depends(visitor)):
        with state["lock"]:
            if not isinstance(current(state), Session):
                raise HTTPException(400, "Points can be added to 2D toy data only.")
            try:
                state["session"].add_point(new.x, new.y, new.label)
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            return snapshot(state)

    @app.post("/api/csv")
    def upload(file: Upload, state=Depends(visitor)):
        with state["lock"]:
            try:
                columns = real.csv_columns(file.text)
            except (ValueError, csv.Error) as error:
                raise HTTPException(400, str(error)) from None
            state["csv"] = file.text
            return {"columns": columns}

    @app.post("/api/test")
    def test(state=Depends(visitor)):
        with state["lock"]:
            session = current(state)
            if not isinstance(session, RealSession):
                raise HTTPException(400, "Only real datasets have test rows.")
            try:
                return session.test_score()
            except Diverged:
                raise HTTPException(409, diverged) from None

    @app.post("/api/xray")
    def look(request: Look, state=Depends(visitor)):
        with state["lock"]:
            if current(state).diverged:
                raise HTTPException(409, diverged)
            return xray.inspect(state["session"], request.layer)

    @app.get("/api/graph/{name}")
    def graph(name: Literal["sum", "neuron", "chain"]):
        return xray.example_graph(name)

    @app.post("/api/lab/reset")
    def lab_reset(config: LabConfig, state=Depends(visitor)):
        with state["lock"]:
            state["lab"] = Lab(config)
            return state["lab"].snapshot()

    @app.post("/api/lab/step")
    def lab_step(state=Depends(visitor)):
        with state["lock"]:
            if state["lab"] is None:
                raise HTTPException(400, "Start the lab first.")
            state["lab"].advance()
            return state["lab"].snapshot()

    @app.get("/api/lab/landscape")
    def lab_landscape(state=Depends(visitor)):
        with state["lock"]:
            if state["lab"] is None:
                raise HTTPException(400, "Start the lab first.")
            return state["lab"].landscapes()

    def reader():
        with digits_lock:
            if shared["digits"] is None:
                shared["digits"] = DigitReader()
        return shared["digits"]

    @app.post("/api/digit")
    def read_digit(drawing: Drawing):
        if int(len(drawing.pixels) ** 0.5) ** 2 != len(drawing.pixels):
            raise HTTPException(400, "The drawing must be square.")
        return reader().read(drawing.pixels, drawing.centre)

    @app.get("/api/digit/sample/{index}")
    def sample_digit(index: int):
        return reader().sample(index)

    @app.post("/api/siren/reset")
    def siren_reset(request: Redraw, state=Depends(visitor)):
        with state["lock"]:
            try:
                state["siren"] = SirenLab(request.target, request.pixels)
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            return state["siren"].snapshot()

    @app.post("/api/siren/step")
    def siren_step(state=Depends(visitor)):
        with state["lock"]:
            if state["siren"] is None:
                raise HTTPException(400, "Choose a picture first.")
            state["siren"].advance()
            return state["siren"].snapshot()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
