"""Training and scoring for any number of classes, on the tensor engine."""

import numpy as np

from ..engine.tensor import Tensor
from ..nn.metrics import confusion_matrix, precision_recall
from ..nn.tensor_losses import softmax_cross_entropy


def evaluate(model, inputs, labels, classes):
    """Loss, accuracy, confusion matrix, precision and recall."""
    logits = model(inputs).data
    predicted = logits.argmax(axis=1)
    matrix = confusion_matrix(labels, predicted, classes)
    precision, recall = precision_recall(matrix)
    return {
        "loss": float(softmax_cross_entropy(Tensor(logits), labels).data),
        "accuracy": float((predicted == labels).mean()),
        "matrix": matrix.tolist(),
        "precision": precision,
        "recall": recall,
        "rows": len(labels),
    }


def probabilities(logits):
    return np.exp(Tensor(logits).log_softmax().data)
