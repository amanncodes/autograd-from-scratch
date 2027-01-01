"""Losses for the tensor engine."""

import numpy as np


def _column(logits, targets):
    """Targets as (rows, 1), so that they cannot broadcast into a square."""
    targets = np.asarray(targets, dtype=float).reshape(-1, 1)
    if logits.shape != targets.shape or targets.size == 0:
        raise ValueError(f"expected outputs of shape {targets.shape}")
    return targets


def tensor_mse(predictions, targets):
    return ((predictions - _column(predictions, targets)) ** 2).mean()


def tensor_bce(logits, targets):
    """Binary cross-entropy from logits; targets are 0 or 1."""
    return (logits.softplus() - logits * _column(logits, targets)).mean()


def softmax_cross_entropy(logits, labels):
    """logits is (rows, classes); labels holds one class number per row."""
    labels = np.asarray(labels)
    rows, classes = logits.shape
    if labels.shape != (rows,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be one whole number per row")
    if labels.min() < 0 or labels.max() >= classes:
        raise ValueError(f"labels must be between 0 and {classes - 1}")
    one_hot = np.eye(classes)[labels]
    return -(logits.log_softmax() * one_hot).sum() / rows
