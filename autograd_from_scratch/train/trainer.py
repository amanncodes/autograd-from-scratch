"""Mini-batch training for binary classification.

With plain SGD the accuracy can dip for an epoch and recover. A lower learning
rate gives smoother curves but needs more epochs.
"""

import random

import numpy as np

from ..nn import SGD, TensorMLP, binary_cross_entropy, mse, tensor_bce, tensor_mse
from .history import History

# loss name -> (loss function, output above this means class 1)
LOSSES = {
    "bce": (binary_cross_entropy, 0.0),  # output is a logit
    "mse": (mse, 0.5),  # output aims at 0 or 1
}
TENSOR_LOSSES = {"bce": tensor_bce, "mse": tensor_mse}


def accuracy(model, inputs, labels, threshold=0.0):
    """Fraction of rows the model classifies correctly."""
    if isinstance(model, TensorMLP):
        outputs = model(inputs).data[:, 0]
        return float(np.mean((outputs > threshold) == np.asarray(labels)))
    correct = sum(
        int(model(x).data > threshold) == y for x, y in zip(inputs, labels)
    )
    return correct / len(labels)


def run_epoch(model, inputs, labels, order, optimiser, rng, batch_size, loss_fn):
    """Shuffle order in place, take one step per mini-batch, return mean loss."""
    rng.shuffle(order)
    total = 0.0
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        outputs = [model(inputs[i]) for i in batch]
        batch_loss = loss_fn(outputs, [labels[i] for i in batch])
        optimiser.zero_grad()
        batch_loss.backward()
        optimiser.step()
        total += batch_loss.data * len(batch)
    return total / len(order)


def run_tensor_epoch(
    model, inputs, labels, order, optimiser, rng, batch_size, loss_fn
):
    """run_epoch for a TensorMLP: each mini-batch goes through in one pass."""
    inputs, labels = np.asarray(inputs, dtype=float), np.asarray(labels)
    rng.shuffle(order)
    total = 0.0
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        model.training = True
        batch_loss = loss_fn(model(inputs[batch]), labels[batch])
        model.training = False
        optimiser.zero_grad()
        batch_loss.backward()
        optimiser.step()
        total += float(batch_loss.data) * len(batch)
    return total / len(order)


def train(
    model,
    inputs,
    labels,
    epochs=50,
    batch_size=16,
    lr=0.1,
    loss="bce",
    seed=0,
    on_epoch=None,
):
    """Train in place and return a History.

    Each epoch shuffles the rows and takes one SGD step per mini-batch.
    on_epoch(epoch, loss, accuracy) is called after every epoch.
    """
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {sorted(LOSSES)}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    loss_fn, threshold = LOSSES[loss]
    epoch_fn = run_epoch
    if isinstance(model, TensorMLP):
        loss_fn, epoch_fn = TENSOR_LOSSES[loss], run_tensor_epoch
    optimiser = SGD(model.parameters(), lr)
    rng = random.Random(seed)
    history = History()
    order = list(range(len(labels)))

    for epoch in range(1, epochs + 1):
        mean_loss = epoch_fn(
            model, inputs, labels, order, optimiser, rng, batch_size, loss_fn
        )
        history.add(mean_loss, accuracy(model, inputs, labels, threshold))
        if on_epoch:
            on_epoch(epoch, history.loss[-1], history.accuracy[-1])
    return history
