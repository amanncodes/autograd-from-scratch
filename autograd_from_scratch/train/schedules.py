"""How the learning rate changes over a run, and when to stop early."""

import math

SCHEDULES = ("constant", "step", "cosine")


def learning_rate(schedule, base, epoch, total):
    """The rate for this epoch (counting from 0) out of total."""
    if schedule == "constant":
        return base
    if schedule == "step":  # halve it at each quarter of the run
        return base * 0.5 ** min(3, 4 * epoch // total)
    if schedule == "cosine":  # glide down to 1% of the start
        share = min(1.0, epoch / max(total - 1, 1))
        return base * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * share)))
    raise ValueError(f"schedule must be one of {SCHEDULES}")


class EarlyStopping:
    """Stop when validation loss has not improved for `patience` epochs.

    The best parameters seen so far are kept and can be put back.
    """

    def __init__(self, parameters, patience=30):
        self.parameters = list(parameters)
        self.patience = patience
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best = None

    def update(self, loss, epoch):
        """Record one epoch. Returns True when training should stop."""
        if loss < self.best_loss:
            self.best_loss, self.best_epoch = loss, epoch
            self.best = [p.data * 1.0 for p in self.parameters]
        return epoch - self.best_epoch >= self.patience

    def restore(self):
        if self.best is not None:
            for p, data in zip(self.parameters, self.best):
                p.data = data * 1.0
