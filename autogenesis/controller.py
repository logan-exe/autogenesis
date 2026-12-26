"""Policies receive pre-intervention signals only, never a test Episode."""

import numpy as np

from .experiment import ACTIONS, PRICES, Episode
from .tasks import FAMILIES


class Controller:
    def __init__(self, fit: list[Episode], seed: int, k: int = 11):
        self.features = np.stack([row.features for row in fit])
        self.preview = np.column_stack((self.features, [row.preview for row in fit]))
        self.cost = np.stack([row.mse for row in fit]) + PRICES
        self.fixed = int(self.cost.mean(axis=0).argmin())
        self.k = min(k, len(fit))

        labels = np.array([FAMILIES.index(row.family) for row in fit])
        self.labels = np.eye(len(FAMILIES))[labels]
        self.table = self._table(self.labels)
        self.shuffled = np.random.default_rng(seed).permutation(self.labels)
        self.control = self._table(self.shuffled)

    def _table(self, labels):
        return (labels.T @ self.cost) / labels.sum(axis=0)[:, None]

    def _neighbors(self, train, query):
        scale = np.maximum(train.std(axis=0), 1e-10)
        distance = np.sum(((train - query) / scale) ** 2, axis=1)
        # Keep all ties at the boundary, including identical-history pairs.
        return distance <= np.partition(distance, self.k - 1)[self.k - 1]

    def choose(self, features, preview=None):
        """Predict actions and a family. A preview adds one extra policy."""
        near = self._neighbors(self.features, features)
        curves = self._neighbors(self.features[:, :3], features[:3])
        posterior = self.labels[near].mean(axis=0)
        shuffled = self.shuffled[near].mean(axis=0)
        choices = {
            "continue": ACTIONS.index("continue"),
            "fixed": self.fixed,
            "loss_only": self.cost[curves].mean(axis=0).argmin(),
            "direct": self.cost[near].mean(axis=0).argmin(),
            "diagnosis": (posterior @ self.table).argmin(),
            "shuffled": (shuffled @ self.control).argmin(),
        }
        if preview is not None:
            extra = self._neighbors(self.preview, np.append(features, preview))
            choices["preview"] = self.cost[extra].mean(axis=0).argmin()
        return choices, FAMILIES[posterior.argmax()]
