"""Small 2D datasets. Each returns (inputs, labels) with labels 0 or 1."""

import math
import random


def _angle(i, count, full):
    return full * i / max(count - 1, 1)


def xor(n=100, noise=0.1, seed=0):
    """Clusters at the corners (+-1, +-1). The label is 1 if the signs differ.

    xor(4, noise=0) is the classic four-row truth table.
    """
    rng = random.Random(seed)
    corners = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    inputs, labels = [], []
    for i in range(n):
        a, b = corners[i % 4]
        inputs.append([a + rng.gauss(0, noise), b + rng.gauss(0, noise)])
        labels.append(int(a != b))
    return inputs, labels


def moons(n=100, noise=0.1, seed=0):
    """Two interleaving half circles."""
    rng = random.Random(seed)
    first = n // 2
    inputs, labels = [], []
    for label, count in ((0, first), (1, n - first)):
        for i in range(count):
            t = _angle(i, count, math.pi)
            if label == 0:
                x, y = math.cos(t), math.sin(t)
            else:
                x, y = 1 - math.cos(t), 0.5 - math.sin(t)
            inputs.append([x + rng.gauss(0, noise), y + rng.gauss(0, noise)])
            labels.append(label)
    return inputs, labels


def circles(n=100, noise=0.05, factor=0.5, seed=0):
    """A small circle (label 1) inside a large one (label 0)."""
    rng = random.Random(seed)
    first = n // 2
    inputs, labels = [], []
    for label, count in ((0, first), (1, n - first)):
        radius = 1.0 if label == 0 else factor
        for i in range(count):
            # stop one step short so the first and last points do not overlap
            t = 2 * math.pi * i / count
            inputs.append(
                [
                    radius * math.cos(t) + rng.gauss(0, noise),
                    radius * math.sin(t) + rng.gauss(0, noise),
                ]
            )
            labels.append(label)
    return inputs, labels


DATASETS = {"xor": xor, "moons": moons, "circles": circles}
