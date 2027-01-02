"""Reading hand-drawn digits with the trained networks."""

from pathlib import Path

import numpy as np

from ..data.images import centre_digit
from ..nn import CNN, TensorMLP
from ..train.classifier import probabilities

MODEL_FILE = Path(__file__).parent / "assets" / "mnist_models.npz"
SAMPLES = 30


def save_models(cnn, mlp, scores, test_images, test_labels):
    MODEL_FILE.parent.mkdir(exist_ok=True)
    arrays = {f"cnn{i}": p.data.astype(np.float32) for i, p in enumerate(cnn.parameters())}
    arrays |= {f"mlp{i}": p.data.astype(np.float32) for i, p in enumerate(mlp.parameters())}
    np.savez_compressed(
        MODEL_FILE,
        cnn_score=scores["cnn"],
        mlp_score=scores["mlp"],
        samples=np.round(test_images[:SAMPLES] * 255).astype(np.uint8),
        sample_labels=test_labels[:SAMPLES],
        **arrays,
    )


class DigitReader:
    def __init__(self, path=MODEL_FILE):
        stored = np.load(path)
        self.cnn, self.mlp = CNN(), TensorMLP(784, [64, 10], "relu", seed=0)
        for name, model in (("cnn", self.cnn), ("mlp", self.mlp)):
            for i, p in enumerate(model.parameters()):
                p.data = stored[f"{name}{i}"].astype(float)
        self.scores = {k: float(stored[f"{k}_score"]) for k in ("cnn", "mlp")}
        self.samples = stored["samples"] / 255.0
        self.sample_labels = stored["sample_labels"]

    def sample(self, index):
        index %= len(self.samples)
        return {"pixels": self.samples[index].ravel().round(3).tolist(),
                "label": int(self.sample_labels[index])}

    def read(self, pixels, centre=True):
        """pixels: 784 or more values in 0..1 forming a square drawing."""
        side = int(round(len(pixels) ** 0.5))
        image = np.asarray(pixels, float).reshape(side, side)
        if centre or side != 28:
            image = centre_digit(image)
        maps = []
        cnn = probabilities(self.cnn(image[None, None], keep=maps).data)[0]
        mlp = probabilities(self.mlp(image.reshape(1, -1)).data)[0]

        def grid(values):
            top = np.abs(values).max() or 1.0
            return np.round(values / top, 2).tolist()

        return {
            "seen": image.round(3).tolist(),
            "cnn": cnn.round(4).tolist(),
            "mlp": mlp.round(4).tolist(),
            "scores": self.scores,
            "filters": [grid(f[0]) for f in self.cnn.conv1.weight.data],
            "maps1": [grid(m) for m in maps[0][0]],
            "maps2": [grid(m) for m in maps[1][0]],
        }
