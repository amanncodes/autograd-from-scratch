"""Small pictures and curves to redraw, and clean-up for hand-drawn digits."""

import numpy as np

SIZE = 48
PICTURES = ("face", "rings", "checks")


def picture(name, size=SIZE):
    """A grey image in 0..1, drawn with maths so that no files are needed."""
    axis = np.linspace(-1, 1, size)
    x, y = np.meshgrid(axis, axis)
    r = np.hypot(x, y)
    if name == "face":
        image = np.where(r < 0.85, 0.85, 0.15)
        for cx in (-0.32, 0.32):
            image[np.hypot(x - cx, y + 0.25) < 0.13] = 0.05
        image[(np.abs(np.hypot(x, y - 0.05) - 0.48) < 0.07) & (y > 0.2)] = 0.05
        return image
    if name == "rings":
        return 0.5 + 0.5 * np.cos(14 * r)
    if name == "checks":
        return ((np.floor((x + 1) * 3) + np.floor((y + 1) * 3)) % 2) * 0.8 + 0.1
    raise ValueError(f"picture must be one of {PICTURES}")


def curve(points=200):
    """A wiggly 1D target with slow and fast parts."""
    x = np.linspace(-1, 1, points)
    return x, 0.5 * np.sin(3 * x) + 0.3 * np.sin(17 * x) * (x > 0)


def coordinates(size=SIZE):
    """(size*size, 2) positions in -1..1, row by row."""
    axis = np.linspace(-1, 1, size)
    x, y = np.meshgrid(axis, axis)
    return np.column_stack([x.ravel(), y.ravel()])


def centre_digit(image):
    """Make a drawing look like MNIST: 20x20 box, centred by weight, in 28x28."""
    image = np.clip(np.asarray(image, float), 0, 1)
    rows, cols = np.nonzero(image > 0.1)
    if not len(rows):
        return np.zeros((28, 28))
    crop = image[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    scale = 20 / max(crop.shape)
    height, width = (max(1, round(side * scale)) for side in crop.shape)
    # Average several samples per pixel so that thin strokes survive.
    ys = ((np.arange(height * 4) + 0.5) * crop.shape[0] / (height * 4)).astype(int)
    xs = ((np.arange(width * 4) + 0.5) * crop.shape[1] / (width * 4)).astype(int)
    small = crop[np.ix_(ys, xs)].reshape(height, 4, width, 4).mean(axis=(1, 3))
    yy, xx = np.indices(small.shape)
    top = round(14 - (yy * small).sum() / small.sum() - 0.5)
    left = round(14 - (xx * small).sum() / small.sum() - 0.5)
    top = min(max(top, 0), 28 - height)
    left = min(max(left, 0), 28 - width)
    result = np.zeros((28, 28))
    result[top : top + height, left : left + width] = small
    return result
