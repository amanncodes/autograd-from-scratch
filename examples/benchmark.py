"""Time one training step on each engine: python examples/benchmark.py"""

import time

from autograd_from_scratch.data import moons
from autograd_from_scratch.nn import (
    MLP,
    SGD,
    TensorMLP,
    binary_cross_entropy,
    tensor_bce,
)


def time_step(step, repeats):
    step()  # warm up
    start = time.perf_counter()
    for _ in range(repeats):
        step()
    return (time.perf_counter() - start) / repeats


def main():
    inputs, labels = moons(n=128, seed=0)
    print(f"{'batch':>5} {'Value (ms)':>12} {'Tensor (ms)':>12} {'speed-up':>9}")
    for batch in (1, 16, 128):
        x, y = inputs[:batch], labels[:batch]
        scalar = MLP(2, [16, 16, 1], seed=0)
        tensor = TensorMLP(2, [16, 16, 1], seed=0)
        scalar_sgd = SGD(scalar.parameters(), 0.01)
        tensor_sgd = SGD(tensor.parameters(), 0.01)

        def scalar_step():
            loss = binary_cross_entropy([scalar(row) for row in x], y)
            scalar_sgd.zero_grad()
            loss.backward()
            scalar_sgd.step()

        def tensor_step():
            loss = tensor_bce(tensor(x), y)
            tensor_sgd.zero_grad()
            loss.backward()
            tensor_sgd.step()

        slow = time_step(scalar_step, 10)
        fast = time_step(tensor_step, 200)
        print(f"{batch:>5} {slow * 1000:>12.2f} {fast * 1000:>12.3f} {slow / fast:>8.0f}x")


if __name__ == "__main__":
    main()
