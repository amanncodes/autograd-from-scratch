"""Fast predictions with NumPy, using a copy of a trained network's weights."""

import numpy as np


def copy_weights(model):
    """One (weights, biases, activation) triple per layer."""
    layers = []
    for layer in model.layers:
        if hasattr(layer, "weight"):  # tensor layer, stored as (n_in, n_out)
            weights = layer.weight.data.T.copy()
            layers.append((weights, layer.bias.data.copy(), layer.activation))
            continue
        weights = np.array([[w.data for w in n.weights] for n in layer.neurons])
        biases = np.array([n.bias.data for n in layer.neurons])
        layers.append((weights, biases, layer.neurons[0].activation))
    return layers


def logits(layers, inputs):
    """Network output for every row of inputs (single-output networks)."""
    return raw_outputs(layers, inputs)[:, 0]


def raw_outputs(layers, inputs):
    """Every output of the network, as (rows, outputs)."""
    values = np.asarray(inputs, dtype=float)
    for weights, biases, activation in layers:
        values = values @ weights.T + biases
        if activation == "tanh":
            values = np.tanh(values)
        elif activation == "relu":
            values = np.maximum(values, 0.0)
        elif activation == "sigmoid":
            values = sigmoid(values)
    return values


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def probability_grid(layers, bounds, size=60):
    """Probability of class 1 on a size x size grid.

    bounds is (x_min, x_max, y_min, y_max). Row 0 is the lowest y. Each value
    is taken at the centre of its cell.
    """
    points = grid_points(bounds, size)
    return sigmoid(logits(layers, points)).reshape(size, size)


def grid_points(bounds, size=60):
    """Centres of a size x size grid over bounds, lowest row first."""
    x_min, x_max, y_min, y_max = bounds
    half = (np.arange(size) + 0.5) / size
    xs = x_min + half * (x_max - x_min)
    ys = y_min + half * (y_max - y_min)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])
