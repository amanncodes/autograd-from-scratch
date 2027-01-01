"""Loading, splitting, scaling, PCA, metrics and test accuracy."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn import metrics as reference
from sklearn.decomposition import PCA as ReferencePCA

from autograd_from_scratch.data.prepare import PCA, Standardiser, stratified_split
from autograd_from_scratch.data.real import from_csv, load
from autograd_from_scratch.nn.metrics import confusion_matrix, precision_recall
from examples.real import run

CSV = "a,b,name,kind\n1,2,x,cat\n,3,y,dog\n4,NA,z,cat\n5,6,w,\n"


def test_split_is_disjoint_complete_and_stratified():
    labels = load("iris").labels
    train, val, test = stratified_split(labels, seed=1)
    assert sorted([*train, *val, *test]) == list(range(150))
    assert [np.bincount(labels[p]).tolist() for p in (train, val, test)] == [
        [30, 30, 30],
        [10, 10, 10],
        [10, 10, 10],
    ]


def test_standardiser_uses_training_statistics_only():
    scaler = Standardiser().fit(np.array([[0.0, 5.0], [2.0, 5.0]]))
    out = scaler.transform(np.array([[4.0, 5.0], [np.nan, np.nan]]))
    np.testing.assert_allclose(out, [[3.0, 0.0], [0.0, 0.0]])


def test_pca_matches_scikit_learn():
    data = load("wine").inputs
    data = Standardiser().fit(data).transform(data)
    mine, theirs = PCA().fit(data), ReferencePCA(2).fit(data)
    np.testing.assert_allclose(
        np.abs(mine.transform(data)), np.abs(theirs.transform(data)), atol=1e-8
    )
    np.testing.assert_allclose(mine.explained, theirs.explained_variance_ratio_)


def test_metrics_match_scikit_learn():
    rng = np.random.default_rng(0)
    actual, predicted = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
    matrix = confusion_matrix(actual, predicted, 3)
    np.testing.assert_array_equal(matrix, reference.confusion_matrix(actual, predicted))
    precision, recall = precision_recall(matrix)
    np.testing.assert_allclose(
        precision, reference.precision_score(actual, predicted, average=None)
    )
    np.testing.assert_allclose(
        recall, reference.recall_score(actual, predicted, average=None)
    )


def test_precision_of_a_class_never_predicted_is_none():
    precision, recall = precision_recall(confusion_matrix([0, 1], [0, 0], 2))
    assert precision == [0.5, None]
    assert recall == [1.0, 0.0]


def test_csv_parsing():
    data = from_csv(CSV, "kind")
    assert data.features == ["a", "b"]
    assert data.classes == ["cat", "dog"]
    assert data.labels.tolist() == [0, 1, 0]
    assert np.isnan(data.inputs).sum() == 2
    assert len(data.notes) == 3


@pytest.mark.parametrize(
    "text, target",
    [
        ("a,b\n", "b"),
        ("a,b\n1,x\n2,x\n", "b"),
        ("a,b\n1,x\n2\n", "b"),
        ("a,b\nfoo,x\nbar,y\n", "b"),
        (CSV, "missing"),
    ],
)
def test_bad_csv_is_rejected(text, target):
    with pytest.raises(ValueError):
        from_csv(text, target)


@pytest.mark.parametrize("name", ["iris", "breast_cancer", "digits"])
def test_reaches_good_test_accuracy(name):
    """The v5 'done when' datasets."""
    _, scores = run(name, epochs=60)
    assert scores["test"]["accuracy"] >= 0.9
