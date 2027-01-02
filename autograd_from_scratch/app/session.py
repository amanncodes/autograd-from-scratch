"""One training run that can be advanced an epoch at a time."""

import random

import numpy as np

from ..data import DATASETS
from ..nn.metrics import confusion_matrix, precision_recall
from ..nn import SGD, TensorMLP, tensor_bce
from ..train import run_tensor_epoch
from ..viz.boundary import copy_weights, logits, probability_grid

MAX_POINTS = 400


class Diverged(Exception):
    """The numbers blew up, usually because the learning rate is too high."""


class Session:
    def __init__(
        self,
        dataset="moons",
        layers=2,
        neurons=8,
        activation="tanh",
        lr=0.3,
        batch_size=16,
        noise=0.1,
        seed=0,
    ):
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.inputs, self.labels = DATASETS[dataset](n=100, noise=noise, seed=seed)
        self.order = list(range(len(self.labels)))
        self.model = TensorMLP(2, [neurons] * layers + [1], activation, seed=seed)
        self.rng = random.Random(seed)
        self.epoch = 0
        self.diverged = False
        # The plotted area is fixed for the run so that the picture stays still.
        xs, ys = zip(*self.inputs)
        self.bounds = (min(xs) - 0.5, max(xs) + 0.5, min(ys) - 0.5, max(ys) + 0.5)

    def step(self):
        """Train for one epoch."""
        if self.diverged:
            raise Diverged
        optimiser = SGD(self.model.parameters(), self.lr)
        # A run that blows up is reported below, so NumPy need not warn too.
        with np.errstate(over="ignore", invalid="ignore"):
            run_tensor_epoch(
                self.model,
                self.inputs,
                self.labels,
                self.order,
                optimiser,
                self.rng,
                self.batch_size,
                tensor_bce,
            )
        if not all(np.isfinite(p.data).all() for p in self.model.parameters()):
            self.diverged = True
            raise Diverged
        self.epoch += 1

    def advance(self):
        self.step()

    def training_data(self):
        """Inputs, labels and loss, for looking at gradients."""
        return np.asarray(self.inputs, float), np.asarray(self.labels), tensor_bce

    def add_point(self, x, y, label):
        if len(self.labels) >= MAX_POINTS:
            raise ValueError(f"the playground holds at most {MAX_POINTS} points")
        self.order.append(len(self.labels))
        self.inputs.append([x, y])
        self.labels.append(label)

    def snapshot(self):
        """Everything the page needs to draw the current state."""
        if self.diverged:
            raise Diverged
        weights = copy_weights(self.model)
        labels = np.array(self.labels)
        with np.errstate(over="ignore", invalid="ignore"):
            z = logits(weights, self.inputs)
            loss = float(np.mean(np.logaddexp(0.0, z) - labels * z))
            grid = probability_grid(weights, self.bounds)
        if not (np.isfinite(loss) and np.isfinite(grid).all()):
            self.diverged = True
            raise Diverged
        matrix = confusion_matrix(labels, (z > 0).astype(int), 2)
        precision, recall = precision_recall(matrix)
        return {
            "kind": "synthetic",
            "matrix": matrix.tolist(),
            "precision": precision,
            "recall": recall,
            "classes": ["0", "1"],
            "axes": ["x", "y"],
            "epoch": self.epoch,
            "loss": loss,
            "accuracy": float(np.mean((z > 0) == labels)),
            "grid": {
                "class": (grid > 0.5).astype(int).tolist(),
                "sure": np.round(np.abs(grid - 0.5) * 2, 3).tolist(),
            },
            "bounds": list(self.bounds),
            "points": [[x, y, t] for (x, y), t in zip(self.inputs, self.labels)],
            "parameters": sum(p.data.size for p in self.model.parameters()),
        }
