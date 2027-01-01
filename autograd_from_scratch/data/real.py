"""Real datasets: the ones bundled with scikit-learn, or your own CSV file."""

import csv
import io
from dataclasses import dataclass, field

import numpy as np

BUILT_IN = ("iris", "wine", "breast_cancer", "digits")
MISSING = {"", "na", "n/a", "nan", "null", "?"}
MAX_ROWS, MAX_COLUMNS, MAX_CLASSES = 5000, 100, 10


@dataclass
class Dataset:
    inputs: np.ndarray  # (rows, features), NaN where a value is missing
    labels: np.ndarray  # (rows,), class numbers from 0
    features: list
    classes: list
    notes: list = field(default_factory=list)


def load(name):
    """Load a built-in dataset. scikit-learn is used only for the raw data."""
    if name not in BUILT_IN:
        raise ValueError(f"dataset must be one of {BUILT_IN}")
    from sklearn import datasets

    raw = getattr(datasets, f"load_{name}")()
    names = getattr(raw, "feature_names", None)
    if names is None:
        names = [f"column_{i}" for i in range(raw.data.shape[1])]
    return Dataset(
        raw.data.astype(float),
        raw.target.astype(int),
        [str(n) for n in names],
        [str(c) for c in raw.target_names],
    )


def _rows(text):
    rows = [r for r in csv.reader(io.StringIO(text.lstrip("\ufeff"))) if r]
    if len(rows) < 2:
        raise ValueError("the CSV needs a header row and some data")
    header = [name.strip() for name in rows[0]]
    if len(set(header)) != len(header):
        raise ValueError("column names must be different from each other")
    if not 2 <= len(header) <= MAX_COLUMNS:
        raise ValueError(f"the CSV needs 2 to {MAX_COLUMNS} columns")
    if len(rows) - 1 > MAX_ROWS:
        raise ValueError(f"the CSV can have at most {MAX_ROWS} rows")
    if any(len(r) != len(header) for r in rows[1:]):
        raise ValueError("some rows have a different number of columns")
    return header, [[v.strip() for v in r] for r in rows[1:]]


def csv_columns(text):
    return _rows(text)[0]


def _number(value):
    """A float, NaN if missing, or None if it is not a number."""
    if value.lower() in MISSING:
        return float("nan")
    try:
        number = float(value)
    except ValueError:
        return None
    return number if np.isfinite(number) else None


def from_csv(text, target):
    """Build a Dataset from CSV text, predicting the column named target.

    Rows without a target are dropped. Columns that are not numeric are left
    out. Missing numbers stay as NaN until they are filled from training data.
    """
    header, rows = _rows(text)
    if target not in header:
        raise ValueError(f"there is no column called {target!r}")
    at = header.index(target)
    kept = [r for r in rows if r[at].lower() not in MISSING]

    notes = []
    if len(kept) < len(rows):
        notes.append(f"dropped {len(rows) - len(kept)} rows with no target")

    columns, names, skipped = [], [], []
    for i, name in enumerate(header):
        if i == at:
            continue
        values = [_number(r[i]) for r in kept]
        if any(v is None for v in values) or all(np.isnan(v) for v in values):
            skipped.append(name)
        else:
            columns.append(values)
            names.append(name)
    if skipped:
        notes.append("left out non-numeric columns: " + ", ".join(skipped))
    if not columns:
        raise ValueError("there are no numeric columns to learn from")

    classes = sorted({r[at] for r in kept})
    if not 2 <= len(classes) <= MAX_CLASSES:
        raise ValueError(
            f"the target needs 2 to {MAX_CLASSES} classes, found {len(classes)}"
        )
    labels = np.array([classes.index(r[at]) for r in kept])
    inputs = np.array(columns, dtype=float).T
    missing = int(np.isnan(inputs).sum())
    if missing:
        notes.append(f"{missing} missing values filled with the training mean")
    return Dataset(inputs, labels, names, classes, notes)
