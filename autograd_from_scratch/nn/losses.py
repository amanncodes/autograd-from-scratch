"""Loss functions. Each returns the mean over the batch as a single Value."""


def _check(predictions, targets):
    if not predictions or len(predictions) != len(targets):
        raise ValueError("predictions and targets must be equal, non-zero length")


def mse(predictions, targets):
    """Mean squared error."""
    _check(predictions, targets)
    total = sum((p - t) ** 2 for p, t in zip(predictions, targets))
    return total / len(targets)


def binary_cross_entropy(logits, targets):
    """Binary cross-entropy taken directly from logits; targets are 0 or 1.

    softplus(z) - y*z equals -[y*log(s) + (1-y)*log(1-s)] with s = sigmoid(z),
    but never takes the log of zero.
    """
    _check(logits, targets)
    total = sum(z.softplus() - z * t for z, t in zip(logits, targets))
    return total / len(targets)
