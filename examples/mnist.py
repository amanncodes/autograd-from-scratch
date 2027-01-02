"""Train a CNN and an MLP on MNIST: python examples/mnist.py

Downloads about 11 MB the first time. Takes several minutes on a laptop.
"""

import argparse
import time

import numpy as np

from autograd_from_scratch.app.digits import MODEL_FILE, save_models
from autograd_from_scratch.data.mnist import load_mnist
from autograd_from_scratch.nn import CNN, Adam, TensorMLP, softmax_cross_entropy


def accuracy(model, images, labels):
    right = 0
    for start in range(0, len(labels), 500):
        part = slice(start, start + 500)
        right += (model(images[part]).data.argmax(axis=1) == labels[part]).sum()
    return right / len(labels)


def fit(name, model, train, test, epochs, seed):
    (x, y), (tx, ty) = train, test
    optimiser = Adam(model.parameters(), lr=0.002)
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        optimiser.lr = 0.002 if epoch < epochs else 0.0005
        order = rng.permutation(len(y))
        for start in range(0, len(y), 64):
            batch = order[start : start + 64]
            loss = softmax_cross_entropy(model(x[batch]), y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        score = accuracy(model, tx, ty)
        print(f"{name} epoch {epoch}: test {score:.2%} ({time.time() - start_time:.0f}s)")
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", action="store_true",
                        help="replace the model the website uses")
    args = parser.parse_args()

    x, y, tx, ty = load_mnist()
    # the CNN wants (batch, 1, 28, 28); the MLP wants (batch, 784)
    cnn, mlp = CNN(seed=args.seed), TensorMLP(784, [64, 10], "relu", seed=args.seed)
    flat, test_flat = x.reshape(len(x), -1), tx.reshape(len(tx), -1)
    images, test_images = x[:, None], tx[:, None]
    scores = {
        "mlp": fit("MLP", mlp, (flat, y), (test_flat, ty), args.epochs, args.seed),
        "cnn": fit("CNN", cnn, (images, y), (test_images, ty), args.epochs, args.seed),
    }
    for name, model in (("MLP", mlp), ("CNN", cnn)):
        count = sum(p.data.size for p in model.parameters())
        print(f"{name}: {count:,} parameters, test {scores[name.lower()]:.2%}")
    if args.save:
        save_models(cnn, mlp, scores, tx, ty)
        print(f"Wrote {MODEL_FILE}")


if __name__ == "__main__":
    main()
