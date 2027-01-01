"""How well a classifier does, beyond plain accuracy."""

import numpy as np


def confusion_matrix(actual, predicted, classes):
    """Rows are the true class, columns the predicted class."""
    matrix = np.zeros((classes, classes), dtype=int)
    np.add.at(matrix, (np.asarray(actual), np.asarray(predicted)), 1)
    return matrix


def precision_recall(matrix):
    """Per class. None where there is nothing to divide by.

    Precision: of the rows called this class, how many really were.
    Recall: of the rows that really were this class, how many were found.
    """
    correct = np.diag(matrix)

    def ratio(totals):
        return [float(c / t) if t else None for c, t in zip(correct, totals)]

    return ratio(matrix.sum(axis=0)), ratio(matrix.sum(axis=1))
