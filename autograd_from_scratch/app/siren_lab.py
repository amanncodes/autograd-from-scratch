"""A sine network and a ReLU network learning to redraw the same target."""

import numpy as np

from ..data.images import SIZE, coordinates, curve, picture
from ..nn import SIREN, Adam, TensorMLP, tensor_mse

STEPS = 25  # per request
LIMIT = 500


class SirenLab:
    def __init__(self, target="face", pixels=None, seed=0):
        self.kind = "curve" if target == "curve" else "image"
        if self.kind == "curve":
            x, y = curve()
            self.inputs, values = x[:, None], y
            omega = 20.0
        else:
            if target == "custom":
                if pixels is None or len(pixels) != SIZE * SIZE:
                    raise ValueError(f"send {SIZE * SIZE} pixel values")
                values = np.clip(np.asarray(pixels, float), 0, 1)
            else:
                values = picture(target).ravel()
            self.inputs = coordinates()
            omega = 30.0
        self.target = np.asarray(values, float).reshape(-1, 1)
        n_in = self.inputs.shape[1]
        siren = SIREN(n_in, hidden=64, layers=3, omega=omega, seed=seed)
        relu = TensorMLP(n_in, [64, 64, 64, 1], "relu", seed=seed)
        # Each network gets a learning rate that suits it.
        self.networks = {
            "siren": (siren, Adam(siren.parameters(), lr=0.001)),
            "relu": (relu, Adam(relu.parameters(), lr=0.005)),
        }
        self.step = 0

    def advance(self, steps=STEPS):
        steps = min(steps, LIMIT - self.step)
        for _ in range(steps):
            for model, optimiser in self.networks.values():
                loss = tensor_mse(model(self.inputs), self.target.ravel())
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
        self.step += max(steps, 0)

    def snapshot(self):
        result = {
            "kind": self.kind,
            "size": SIZE,
            "step": self.step,
            "done": self.step >= LIMIT,
            "target": self.target.ravel().round(3).tolist(),
        }
        for name, (model, _) in self.networks.items():
            out = model(self.inputs).data
            result[name] = {
                "values": out.ravel().round(3).tolist(),
                "error": float(((out - self.target) ** 2).mean()),
            }
        return result
