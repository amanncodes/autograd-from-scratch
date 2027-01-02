"""A training run on a real dataset, with validation and test rows."""

import random

import numpy as np

from ..data.prepare import PCA, Standardiser, stratified_split
from ..nn import SGD, TensorMLP, softmax_cross_entropy
from ..train import run_tensor_epoch
from ..train.classifier import evaluate, probabilities
from ..viz.boundary import copy_weights, grid_points, raw_outputs
from .session import Diverged


class RealSession:
    """view is "pair" (two features), "pca" (two components) or "all".

    The first two train on exactly the two numbers shown, so the boundary is
    the whole model. "all" uses every feature and has no picture.
    """

    def __init__(
        self,
        data,
        view="pca",
        x_feature=0,
        y_feature=1,
        layers=1,
        neurons=16,
        activation="tanh",
        lr=0.1,
        batch_size=16,
        seed=0,
    ):
        self.data = data
        self.lr, self.batch_size = lr, batch_size
        train, val, test = stratified_split(data.labels, seed=seed)
        scaler = Standardiser().fit(data.inputs[train])
        inputs = scaler.transform(data.inputs)
        self.axis_names = None

        if view == "pair":
            chosen = [x_feature, y_feature]
            if max(chosen) >= len(data.features) or x_feature == y_feature:
                raise ValueError("choose two different features")
            inputs = inputs[:, chosen]
            self.axis_names = [f"{data.features[i]} (scaled)" for i in chosen]
        elif view == "pca":
            pca = PCA().fit(inputs[train])
            inputs = pca.transform(inputs)
            self.axis_names = [
                f"PC{i + 1} ({share:.0%} of variance)"
                for i, share in enumerate(pca.explained)
            ]

        self.parts = {
            name: (inputs[rows], data.labels[rows])
            for name, rows in (("train", train), ("val", val), ("test", test))
        }
        self.classes = len(data.classes)
        sizes = [neurons] * layers + [self.classes]
        self.model = TensorMLP(inputs.shape[1], sizes, activation, seed=seed)
        self.rng = random.Random(seed)
        self.order = list(range(len(train)))
        self.epoch = 0
        self.diverged = False
        self.bounds = None
        if self.axis_names:
            seen = np.vstack([self.parts["train"][0], self.parts["val"][0]])
            low, high = seen.min(axis=0) - 0.5, seen.max(axis=0) + 0.5
            self.bounds = (low[0], high[0], low[1], high[1])

    def step(self):
        if self.diverged:
            raise Diverged
        with np.errstate(over="ignore", invalid="ignore"):
            run_tensor_epoch(
                self.model,
                *self.parts["train"],
                self.order,
                SGD(self.model.parameters(), self.lr),
                self.rng,
                self.batch_size,
                softmax_cross_entropy,
            )
        if not all(np.isfinite(p.data).all() for p in self.model.parameters()):
            self.diverged = True
            raise Diverged

    # step() is wrapped so that the epoch counter only counts finished epochs.
    def advance(self):
        self.step()
        self.epoch += 1

    def training_data(self):
        return (*self.parts["train"], softmax_cross_entropy)

    def _boundary(self, size=60):
        outputs = raw_outputs(copy_weights(self.model), grid_points(self.bounds, size))
        probs = probabilities(outputs)
        even = 1.0 / self.classes
        sure = (probs.max(axis=1) - even) / (1.0 - even)
        return {
            "class": probs.argmax(axis=1).reshape(size, size).tolist(),
            "sure": np.round(sure, 3).reshape(size, size).tolist(),
        }

    def snapshot(self):
        if self.diverged:
            raise Diverged
        train = evaluate(self.model, *self.parts["train"], self.classes)
        val = evaluate(self.model, *self.parts["val"], self.classes)
        points = []
        if self.bounds:
            for name, held_out in (("train", 0), ("val", 1)):
                inputs, labels = self.parts[name]
                points += [
                    [round(float(x), 3), round(float(y), 3), int(t), held_out]
                    for (x, y), t in zip(inputs, labels)
                ]
        sizes = {name: len(part[1]) for name, part in self.parts.items()}
        return {
            "kind": "real",
            "epoch": self.epoch,
            "loss": train["loss"],
            "val_loss": val["loss"],
            "accuracy": val["accuracy"],
            "matrix": val["matrix"],
            "precision": val["precision"],
            "recall": val["recall"],
            "classes": self.data.classes,
            "features": self.data.features,
            "axes": self.axis_names,
            "bounds": list(map(float, self.bounds)) if self.bounds else None,
            "grid": self._boundary() if self.bounds else None,
            "points": points,
            "split": sizes,
            "notes": self.data.notes,
            "parameters": sum(p.data.size for p in self.model.parameters()),
        }

    def test_score(self):
        if self.diverged:
            raise Diverged
        return evaluate(self.model, *self.parts["test"], self.classes)
