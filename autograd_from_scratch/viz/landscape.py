"""A 2D slice through the loss surface, showing the path training took.

A network has hundreds of weights, so this draws only the flat plane along
which they moved the most (PCA of the saved weights, after Li et al., 2018).
"""

import numpy as np

SIZE = 25


def flatten(parameters):
    return np.concatenate([p.data.ravel() for p in parameters])


def assign(parameters, vector):
    at = 0
    for p in parameters:
        size = p.data.size
        p.data = vector[at : at + size].reshape(p.data.shape).copy()
        at += size


def landscape(model, path, loss_of, size=SIZE):
    """Loss over a plane through the final weights, and the path drawn on it.

    path is a list of flattened weights; loss_of() returns the loss for the
    weights currently in the model, which are restored afterwards.
    """
    parameters = model.parameters()
    original = flatten(parameters)
    points = np.array(path)
    centre = points[-1]
    offsets = points - centre
    if len(points) < 3 or not np.any(offsets):
        return None
    _, values, rows = np.linalg.svd(offsets - offsets.mean(axis=0), full_matrices=False)
    axes = rows[:2]
    on_plane = offsets @ axes.T
    low, high = on_plane.min(axis=0), on_plane.max(axis=0)
    margin = 0.25 * np.maximum(high - low, 1e-3)
    low, high = low - margin, high + margin

    xs = np.linspace(low[0], high[0], size)
    ys = np.linspace(low[1], high[1], size)
    grid = []
    for y in ys:
        row = []
        for x in xs:
            assign(parameters, centre + x * axes[0] + y * axes[1])
            row.append(round(float(loss_of()), 5))
        grid.append(row)
    assign(parameters, original)

    unit = (on_plane - low) / (high - low)  # 0..1 inside the picture
    variance = values**2
    return {
        "grid": grid,
        "path": np.round(unit, 4).tolist(),
        "explained": float(variance[:2].sum() / variance.sum()),
    }
