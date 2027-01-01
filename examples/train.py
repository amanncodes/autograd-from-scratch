"""Train an MLP on a 2D dataset: python examples/train.py moons"""

import argparse

from autograd_from_scratch.data import DATASETS
from autograd_from_scratch.nn import MLP
from autograd_from_scratch.train import accuracy, train
from autograd_from_scratch.viz.curves import save_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(DATASETS), nargs="?", default="moons")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    make = DATASETS[args.dataset]
    inputs, labels = make(n=100, seed=args.seed)
    model = MLP(2, [16, 16, 1], seed=args.seed)
    print(f"{args.dataset}: {len(model.parameters())} parameters")

    def report(epoch, loss, acc):
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:3d}  loss {loss:.4f}  accuracy {acc:.0%}")

    history = train(
        model,
        inputs,
        labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        on_epoch=report,
    )

    new_inputs, new_labels = make(n=200, seed=args.seed + 1)
    print(f"accuracy on new points: {accuracy(model, new_inputs, new_labels):.1%}")

    path = f"curves_{args.dataset}.png"
    save_curves(history, path, title=args.dataset)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
