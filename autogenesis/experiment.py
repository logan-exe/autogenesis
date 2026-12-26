"""Common training prefix, counterfactual branches and offline rule selection."""

from dataclasses import dataclass

import numpy as np

from .network import Network, Rule, library
from .tasks import FAMILIES, TRANSFER, Data, Task, generate

ACTIONS = ("keep", "continue", "grow", "products", "sensor", "rule", "grow+rule")
BUDGET = 14 * 72
SENSOR_PRICE = 0.15
PREVIEW_PRICE = 0.02
PRICES = np.array([SENSOR_PRICE if a == "sensor" else 0.0 for a in ACTIONS])
FEATURES = ("initial", "middle", "final", "gradient", "product_signal", "hinge_signal")


def products(x):
    u, v, c = x.T
    return np.column_stack((u * v, c * u, c * v))


def design(data: Data, action: str = "continue"):
    x = np.column_stack((data.x, np.ones(len(data.y))))
    if action == "sensor":
        return np.column_stack((x, data.sensor))
    if action == "products":
        return np.column_stack((x, products(data.x)))
    return x


@dataclass(frozen=True)
class Checkpoint:
    task: Task
    model: Network
    features: np.ndarray

    def preview(self):
        """Only the paid policy sees these twelve channel values."""
        train = self.task.train
        residual = train.y[:12] - self.model.forward(design(train)[:12])[0]
        sensor = train.sensor[:12]
        scale = np.linalg.norm(residual) * np.linalg.norm(sensor)
        return float(residual @ sensor / (scale + 1e-12))


def prepare(family, pool, index, seed):
    task = generate(family, pool, index, seed)
    model = Network.start(task.init)
    x, y = design(task.train), task.train.y
    losses = [model.loss(x, y)]
    for context in (1, -1):
        # Opposing tasks arrive sequentially. Both become available for replay.
        subset = x[:, 2] == context if family == "conflict" else slice(None)
        model.train(x[subset], y[subset], Rule(task.rate), 12)
        losses.append(model.loss(x, y))
    residual = y - model.forward(x)[0]
    interaction = np.max(np.abs(products(x[:, :3]).T @ residual)) / len(y)
    hinges = np.abs(x[:, :2]) - np.sqrt(3) / 2
    curvature = np.max(np.abs(hinges.T @ residual)) / len(y)
    gradient = np.linalg.norm(model.gradient(x, y))
    features = np.array([*losses, gradient, interaction, curvature])
    return Checkpoint(task, model, features)


@dataclass(frozen=True)
class Branch:
    model: Network
    steps: int
    action: str

    def score(self, data):
        return self.model.loss(design(data, self.action), data.y)


def intervene(state: Checkpoint, action: str, rule: Rule):
    if action not in ACTIONS:
        raise ValueError(action)
    task = state.task
    x = design(task.train, action)
    grow = action in ("grow", "grow+rule")
    model = state.model.fork(task.growth, grow=grow, extra=x.shape[1] - 4)
    update = rule if action in ("rule", "grow+rule") else Rule(task.rate)
    steps = 0 if action == "keep" else BUDGET // model.size
    model.train(x, task.train.y, update, steps)
    return Branch(model, steps, action)


def search_rules(count, seed):
    states = [
        prepare(f, "search", i, seed) for i in range(count) for f in FAMILIES
    ]
    scores = {}
    for rule in library():
        scores[rule] = float(np.mean([
            intervene(s, "rule", rule).score(s.task.validation) for s in states
        ]))
    return min(scores, key=scores.get), scores


@dataclass(frozen=True)
class Episode:
    index: int
    family: str
    features: np.ndarray
    preview: float
    mse: np.ndarray


def evaluate_pool(pool, count, seed, rule):
    """Fit on validation outcomes only. Evaluation rows contain test outcomes."""
    if pool not in ("fit", "test"):
        raise ValueError(pool)
    families = FAMILIES if pool == "fit" else (*FAMILIES, TRANSFER)
    episodes = []
    for index in range(count):
        for family in families:
            state = prepare(family, pool, index, seed)
            data = state.task.validation if pool == "fit" else state.task.test
            mse = np.array([
                intervene(state, action, rule).score(data) for action in ACTIONS
            ])
            if not np.isfinite(mse).all():
                raise ArithmeticError(f"Nonfinite MSE in {family} {pool} {index}")
            episodes.append(Episode(index, family, state.features, state.preview(), mse))
    return episodes
