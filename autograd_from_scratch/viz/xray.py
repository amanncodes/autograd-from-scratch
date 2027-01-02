"""Looking inside a network: activations, weights, gradients and small graphs."""

import numpy as np

from ..data.prepare import PCA
from ..engine import Value
from .boundary import copy_weights, grid_points, sigmoid

MAX_SHOWN = 10  # neurons drawn per layer
MAX_MAPS = 16
MAP_SIZE = 24
HIST_RANGE = (-8.0, 1.0)  # log10 of the gradient size


def layer_outputs(layers, inputs):
    """The output of every layer, first hidden layer first."""
    values, outputs = np.asarray(inputs, float), []
    for weights, biases, activation in layers:
        values = values @ weights.T + biases
        if activation == "tanh":
            values = np.tanh(values)
        elif activation == "relu":
            values = np.maximum(values, 0.0)
        elif activation == "sigmoid":
            values = sigmoid(values)
        outputs.append(values)
    return outputs


def _scaled(values, activation):
    """Bring a neuron's outputs into -1..1 so that it can be coloured."""
    if activation == "sigmoid":
        return 2.0 * values - 1.0
    if activation == "tanh":
        return values
    return values / (np.abs(values).max() or 1.0)


def inspect(session, layer=0):
    """Everything the "Look inside" page draws, for the chosen layer."""
    model = session.model
    inputs, labels, loss_fn = session.training_data()
    for p in model.parameters():
        p.grad = np.zeros_like(p.data)
    loss_fn(model(inputs), labels).backward()

    layers = copy_weights(model)
    layer = min(layer, len(layers) - 1)
    gradients = [dense.weight.grad for dense in model.layers]
    sizes = [inputs.shape[1]] + [len(b) for _, b, _ in layers]

    def shown(arrays):
        return [np.round(a[:MAX_SHOWN, :MAX_SHOWN], 8).tolist() for a in arrays]

    sizes_of_gradient = np.log10(np.abs(gradients[layer]).ravel() + 1e-30)
    counts, _ = np.histogram(
        np.clip(sizes_of_gradient, *HIST_RANGE), bins=18, range=HIST_RANGE
    )
    result = {
        "sizes": sizes,
        "layer": layer,
        "weights": shown([dense.weight.data for dense in model.layers]),
        "gradients": shown(gradients),
        "mean_gradient": [float(np.abs(g).mean()) for g in gradients],
        "histogram": counts.tolist(),
        "maps": None,
        "hidden": None,
    }

    _, _, activation = layers[layer]
    if session.bounds is not None and inputs.shape[1] == 2:
        grid = grid_points(session.bounds, MAP_SIZE)
        values = layer_outputs(layers, grid)[layer][:, :MAX_MAPS]
        result["maps"] = [
            np.round(_scaled(column, activation), 2).reshape(MAP_SIZE, MAP_SIZE).tolist()
            for column in values.T
        ]

    # The output layer is the answer itself, so "hidden space" stops before it.
    hidden = min(layer, len(layers) - 2)
    if hidden >= 0:
        space = layer_outputs(layers, inputs)[hidden]
        method = "Each axis is one neuron."
        if space.shape[1] > 2:
            space = PCA().fit(space).transform(space)
            method = f"Layer {hidden + 1}, squeezed to 2D."
        elif space.shape[1] == 1:
            space = np.column_stack([space[:, 0], np.zeros(len(space))])
            method = "One neuron, so one line."
        space = np.nan_to_num(space)
        result["hidden"] = {
            "points": [
                [round(float(x), 4), round(float(y), 4), int(t)]
                for (x, y), t in zip(space, labels)
            ],
            "method": method,
        }
    return result


def describe_graph(root):
    """Nodes in the order the forward pass computes them, with gradients."""
    root.backward()
    order = root.topological_order()
    index = {node: i for i, node in enumerate(order)}
    nodes, depth = [], {}
    for node in order:
        depth[node] = 1 + max((depth[p] for p in node.parents), default=-1)
        nodes.append(
            {
                "label": node.label,
                "op": node.op,
                "data": node.data,
                "grad": node.grad,
                "depth": depth[node],
                "parents": [index[p] for p in node.parents],
            }
        )
    return {"nodes": nodes}


def example_graph(name):
    def named(value, label):
        value.label = label
        return value

    if name == "sum":
        a, b, c = Value(2, label="a"), Value(3, label="b"), Value(1, label="c")
        e = named(named(a * b, "a × b") + c, "+ c")
        return describe_graph(named(e**2, "result"))
    if name == "neuron":
        x1, x2 = Value(1.0, label="input 1"), Value(-0.5, label="input 2")
        w1, w2 = Value(0.8, label="weight 1"), Value(0.4, label="weight 2")
        bias = Value(0.1, label="bias")
        total = named(named(x1 * w1, "in1 × w1") + named(x2 * w2, "in2 × w2"), "sum")
        guess = named(named(total + bias, "sum + bias").tanh(), "guess")
        miss = named(guess + Value(-1.0, label="- answer"), "miss")
        return describe_graph(named(miss**2, "mistake"))
    value = Value(0.5, label="input")
    for i in range(4):
        value = named(value.sigmoid(), f"layer {i + 1}")
    return describe_graph(value)
