"""Download and read MNIST, the 70,000 handwritten digits."""

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

SOURCE = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = {  # name: md5 of the official file
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def _fetch(name, folder):
    path = folder / name
    if not path.exists():
        print(f"downloading {name}")
        with urllib.request.urlopen(SOURCE + name, timeout=60) as reply:
            path.write_bytes(reply.read())
    if hashlib.md5(path.read_bytes()).hexdigest() != FILES[name]:
        path.unlink()
        raise ValueError(f"{name} was damaged; run again to download it")
    return path


def _read(path):
    raw = gzip.decompress(path.read_bytes())
    dims = raw[3]
    shape = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * dims).reshape(shape)


def load_mnist(folder="mnist_data"):
    """(train_images, train_labels, test_images, test_labels), pixels 0..1."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    x, y, tx, ty = (_read(_fetch(name, folder)) for name in FILES)
    return x / 255.0, y.astype(int), tx / 255.0, ty.astype(int)
