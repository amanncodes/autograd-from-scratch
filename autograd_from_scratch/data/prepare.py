"""Splitting, standardising and PCA, written with NumPy."""

import numpy as np


def stratified_split(labels, validation=0.2, test=0.2, seed=0):
    """Row numbers for train, validation and test.

    Each class is split in the same proportions, so a rare class cannot end up
    entirely in one part.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for label in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == label))
        if len(rows) < 3:
            raise ValueError("every class needs at least 3 rows")
        n_test = max(1, round(len(rows) * test))
        n_val = max(1, round(len(rows) * validation))
        parts[2].extend(rows[:n_test])
        parts[1].extend(rows[n_test : n_test + n_val])
        parts[0].extend(rows[n_test + n_val :])
    return tuple(np.sort(np.array(part)) for part in parts)


class Standardiser:
    """Scale each column to mean 0 and spread 1.

    Fit it on the training rows only, so nothing about validation or test data
    leaks into training. Missing values become the training mean.
    """

    def fit(self, inputs):
        present = ~np.isnan(inputs)
        count = np.maximum(present.sum(axis=0), 1)
        self.mean = np.where(present, inputs, 0.0).sum(axis=0) / count
        squares = np.where(present, inputs - self.mean, 0.0) ** 2
        spread = np.sqrt(squares.sum(axis=0) / count)
        self.spread = np.where(spread > 0, spread, 1.0)
        return self

    def transform(self, inputs):
        filled = np.where(np.isnan(inputs), self.mean, inputs)
        return (filled - self.mean) / self.spread


class PCA:
    """The directions along which the training data varies most."""

    def __init__(self, components=2):
        self.components = components

    def fit(self, inputs):
        if min(inputs.shape) < self.components:
            raise ValueError(f"PCA needs at least {self.components} columns")
        self.mean = inputs.mean(axis=0)
        _, values, rows = np.linalg.svd(inputs - self.mean, full_matrices=False)
        axes = rows[: self.components]
        # A direction's sign is arbitrary; fix it so runs look the same.
        largest = axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)]
        self.axes = axes * np.sign(largest)[:, None]
        variance = values**2
        self.explained = variance[: self.components] / variance.sum()
        return self

    def transform(self, inputs):
        return (inputs - self.mean) @ self.axes.T
