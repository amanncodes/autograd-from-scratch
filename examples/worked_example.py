"""L = (a*b + c)**2 with a=2, b=3, c=1. Expect dL/da = 42 and dL/db = 28."""

from pathlib import Path

from autograd_from_scratch import Value
from autograd_from_scratch.viz import format_graph, to_dot


def main():
    a = Value(2, label="a")
    b = Value(3, label="b")
    c = Value(1, label="c")
    d = a * b
    d.label = "d"
    e = d + c
    e.label = "e"
    loss = e**2
    loss.label = "L"

    loss.backward()
    print(format_graph(loss))

    Path("worked_example.dot").write_text(to_dot(loss), encoding="utf-8")
    print("\nWrote worked_example.dot")


if __name__ == "__main__":
    main()
