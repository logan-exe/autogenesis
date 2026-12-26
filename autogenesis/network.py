"""One hidden layer with a linear skip connection and explicit derivatives."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Rule:
    rate: float
    decay: float = 0.0
    transform: str = "raw"

    def direction(self, moment):
        if self.transform == "raw":
            return moment
        if self.transform == "sign":
            return np.sign(moment)
        if self.transform == "rms":
            return moment / (np.sqrt(np.mean(moment**2)) + 1e-8)
        raise ValueError(self.transform)


def library():
    for args in product((0.01, 0.04, 0.16), (0.0, 0.8), ("raw", "sign", "rms")):
        yield Rule(*args)


@dataclass
class Network:
    # Rows of hidden contain three input weights, a bias and an output weight.
    hidden: np.ndarray
    skip: np.ndarray

    @classmethod
    def start(cls, seed):
        rng = np.random.default_rng(seed)
        return cls(rng.normal(0, 0.35, (2, 5)), np.zeros(4))

    @property
    def size(self):
        return self.hidden.size + self.skip.size

    def fork(self, seed, grow=False, extra=0):
        """New outgoing and skip weights start at zero to preserve predictions."""
        hidden = self.hidden.copy()
        if grow:
            rows = np.random.default_rng(seed).normal(0, 0.5, (4, 5))
            rows[:, -1] = 0.0
            hidden = np.vstack((hidden, rows))
        return Network(hidden, np.pad(self.skip, (0, extra)))

    def forward(self, x):
        h = np.maximum(0, x[:, :4] @ self.hidden[:, :4].T)
        return h @ self.hidden[:, -1] + x @ self.skip, h

    def loss(self, x, y):
        return float(np.mean((self.forward(x)[0] - y) ** 2))

    def gradient(self, x, y):
        pred, h = self.forward(x)
        error = (pred - y) * (2 / len(y))
        back = error[:, None] * self.hidden[:, -1] * (h > 0)
        hidden = np.column_stack((back.T @ x[:, :4], h.T @ error))
        return np.concatenate((hidden.ravel(), x.T @ error))

    def train(self, x, y, rule, steps):
        moment = np.zeros(self.size)
        for _ in range(steps):
            gradient = self.gradient(x, y)
            gradient /= max(1.0, np.linalg.norm(gradient) / 2.0)
            moment = rule.decay * moment + (1 - rule.decay) * gradient
            delta = rule.rate * rule.direction(moment)
            self.hidden -= delta[: self.hidden.size].reshape(self.hidden.shape)
            self.skip -= delta[self.hidden.size :]
