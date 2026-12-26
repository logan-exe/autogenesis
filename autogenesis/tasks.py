"""Episode generators. Each split has an independent random stream."""

from dataclasses import dataclass

import numpy as np

FAMILIES = ("hinges", "slow", "product", "conflict", "missing", "noise")
TRANSFER = "wave"
POOLS = ("search", "fit", "test")


@dataclass(frozen=True)
class Data:
    x: np.ndarray
    y: np.ndarray
    sensor: np.ndarray


@dataclass(frozen=True)
class Task:
    train: Data
    validation: Data
    test: Data
    rate: float
    init: np.random.SeedSequence
    growth: np.random.SeedSequence


def generate(family: str, pool: str, index: int, seed: int) -> Task:
    """Couple missing and noise exactly, varying only what the sensor returns."""
    stream = "missing" if family == "noise" else family
    key = (seed, POOLS.index(pool), index, (*FAMILIES, TRANSFER).index(stream))
    spec, train, val, test, init, growth = np.random.SeedSequence(key).spawn(6)
    rng = np.random.default_rng(spec)
    theta = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(theta), np.sin(theta)])
    amplitude = rng.uniform(0.8, 1.2)
    rate = rng.uniform(0.045, 0.085)
    if family == "slow":
        rate *= 0.015

    def draw(source, size):
        rng = np.random.default_rng(source)
        uv = rng.uniform(-np.sqrt(3), np.sqrt(3), (size, 2))
        context = rng.permutation(np.tile([-1.0, 1.0], size // 2))
        x = np.column_stack((uv, context))
        u, v = uv.T
        signal = uv @ direction
        hidden = rng.standard_normal(size)
        decoy = rng.standard_normal(size)
        if family == "hinges":
            target = np.abs(uv).sum(axis=1) - np.sqrt(3)
        elif family == "slow":
            target = signal
        elif family == "product":
            target = u * v
        elif family == "conflict":
            target = context * signal
        elif family == TRANSFER:
            target = np.sin(3 * signal)
        else:
            target = 0.5 * signal + hidden
        y = amplitude * target + rng.normal(0, 0.04, size)
        return Data(x, y, hidden if family == "missing" else decoy)

    return Task(draw(train, 96), draw(val, 96), draw(test, 384), rate, init, growth)
