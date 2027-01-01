"""Train on every feature and report test scores: python examples/real.py"""

import random

from autograd_from_scratch.data.prepare import Standardiser, stratified_split
from autograd_from_scratch.data.real import BUILT_IN, load
from autograd_from_scratch.nn import SGD, TensorMLP, softmax_cross_entropy
from autograd_from_scratch.train import run_tensor_epoch
from autograd_from_scratch.train.classifier import evaluate


def run(name, epochs=100, seed=0):
    data = load(name)
    train, val, test = stratified_split(data.labels, seed=seed)
    inputs = Standardiser().fit(data.inputs[train]).transform(data.inputs)
    classes = len(data.classes)
    model = TensorMLP(inputs.shape[1], [16, classes], seed=seed)
    optimiser, rng = SGD(model.parameters(), 0.1), random.Random(seed)
    order = list(range(len(train)))
    for _ in range(epochs):
        run_tensor_epoch(
            model, inputs[train], data.labels[train], order, optimiser, rng,
            16, softmax_cross_entropy,
        )
    return data, {
        part: evaluate(model, inputs[rows], data.labels[rows], classes)
        for part, rows in (("validation", val), ("test", test))
    }


def main():
    for name in BUILT_IN:
        data, scores = run(name)
        test = scores["test"]
        print(f"\n{name}: validation {scores['validation']['accuracy']:.1%}, "
              f"test {test['accuracy']:.1%} on {test['rows']} rows")
        print(f"{'class':<12} {'precision':>9} {'recall':>7}")
        for label, p, r in zip(data.classes, test["precision"], test["recall"]):
            shown = ["-" if v is None else f"{v:.0%}" for v in (p, r)]
            print(f"{label:<12} {shown[0]:>9} {shown[1]:>7}")


if __name__ == "__main__":
    main()
