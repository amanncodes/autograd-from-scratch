"""The optimisation lab: two networks trained side by side on the same dots."""

import random
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..data import DATASETS
from ..nn import OPTIMISERS, TensorMLP, tensor_bce
from ..train import run_tensor_epoch
from ..train.schedules import EarlyStopping, learning_rate
from ..viz.boundary import copy_weights, logits, probability_grid
from ..viz.landscape import flatten, landscape

ROUNDS = 400  # length of a full run
CHUNK = 10  # epochs per request


class RunConfig(BaseModel):
    optimiser: Literal["sgd", "momentum", "rmsprop", "adam"] = "adam"
    lr: float = Field(0.03, gt=0, le=1)
    schedule: Literal["constant", "step", "cosine"] = "constant"
    weight_decay: float = Field(0.0, ge=0, le=0.3)
    dropout: float = Field(0.0, ge=0, le=0.7)
    early_stopping: bool = False


class LabConfig(BaseModel):
    dataset: Literal["moons", "circles", "xor"] = "moons"
    train_points: int = Field(40, ge=12, le=200)
    noise: float = Field(0.3, ge=0, le=0.6)
    neurons: int = Field(64, ge=2, le=64)
    seed: int = Field(0, ge=0, le=1_000_000)
    a: RunConfig = RunConfig()
    b: RunConfig = RunConfig(weight_decay=0.01)


class Run:
    def __init__(self, config, shared, train, val):
        self.config = config
        self.train, self.val = train, val
        self.model = TensorMLP(
            2, [shared.neurons, shared.neurons, 1], seed=shared.seed,
            dropout=config.dropout,
        )
        self.optimiser = OPTIMISERS[config.optimiser](
            self.model.parameters(), config.lr, weight_decay=config.weight_decay
        )
        self.stopper = (
            EarlyStopping(self.model.parameters()) if config.early_stopping else None
        )
        self.rng = random.Random(shared.seed)
        self.order = list(range(len(train[1])))
        self.epoch = 0
        self.stopped = self.diverged = False
        self.history = {"train": [], "val": [], "accuracy": []}
        self.path = [flatten(self.model.parameters())]
        self._record()

    def loss(self, part):
        inputs, labels = part
        z = logits(copy_weights(self.model), inputs)
        return float(np.mean(np.logaddexp(0.0, z) - labels * z))

    def _record(self):
        z = logits(copy_weights(self.model), self.val[0])
        self.history["train"].append(self.loss(self.train))
        self.history["val"].append(self.loss(self.val))
        self.history["accuracy"].append(float(np.mean((z > 0) == self.val[1])))

    def advance(self):
        if self.stopped or self.diverged or self.epoch >= ROUNDS:
            return
        self.optimiser.lr = learning_rate(
            self.config.schedule, self.config.lr, self.epoch, ROUNDS
        )
        with np.errstate(over="ignore", invalid="ignore"):
            run_tensor_epoch(
                self.model, *self.train, self.order, self.optimiser, self.rng,
                16, tensor_bce,
            )
        if not all(np.isfinite(p.data).all() for p in self.model.parameters()):
            self.diverged = True
            return
        self.epoch += 1
        self._record()
        if self.epoch % 4 == 0:
            self.path.append(flatten(self.model.parameters()))
        if self.stopper and self.stopper.update(self.history["val"][-1], self.epoch):
            self.stopper.restore()
            self.stopped = True
            self.path.append(flatten(self.model.parameters()))


class Lab:
    def __init__(self, config):
        make = DATASETS[config.dataset]
        train = make(n=config.train_points, noise=config.noise, seed=config.seed)
        val = make(n=200, noise=config.noise, seed=config.seed + 1)
        self.train = tuple(np.array(part) for part in train)
        self.val = tuple(np.array(part) for part in val)
        everything = np.vstack([self.train[0], self.val[0]])
        low, high = everything.min(axis=0) - 0.3, everything.max(axis=0) + 0.3
        self.bounds = tuple(map(float, (low[0], high[0], low[1], high[1])))
        self.runs = [Run(c, config, self.train, self.val) for c in (config.a, config.b)]

    def advance(self, epochs=CHUNK):
        for run in self.runs:
            for _ in range(epochs):
                run.advance()

    def _run_state(self, run):
        diverged = run.diverged
        state = {
            "epoch": run.epoch,
            "diverged": diverged,
            "stopped_at": run.stopper.best_epoch if run.stopped else None,
            "history": run.history,
            "grid": None,
        }
        if not diverged:
            grid = probability_grid(copy_weights(run.model), self.bounds, 40)
            state["grid"] = np.round(grid, 3).tolist()
            # With early stopping these describe the restored, best weights.
            state["train_loss"] = run.loss(run.train)
            state["val_loss"] = run.loss(run.val)
        return state

    def snapshot(self):
        points = [
            [float(x), float(y), int(t), held]
            for held, part in enumerate((self.train, self.val))
            for (x, y), t in zip(*part)
        ]
        return {
            "bounds": self.bounds,
            "points": points,
            "runs": [self._run_state(run) for run in self.runs],
            "done": all(
                r.stopped or r.diverged or r.epoch >= ROUNDS for r in self.runs
            ),
        }

    def landscapes(self):
        return [
            None if run.diverged
            else landscape(run.model, run.path, lambda r=run: r.loss(r.train))
            for run in self.runs
        ]
