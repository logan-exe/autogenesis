import unittest

import numpy as np

from scripts.pair_bound import bounds


class BoundTests(unittest.TestCase):
    def test_information_only_helps_when_the_best_actions_differ(self):
        # Draw one has opposite optimal actions. Draw two shares a minimizer.
        shared, separate = bounds(np.array([[[0, 4], [2, 0]], [[1, 4], [0, 2]]]))
        np.testing.assert_allclose(shared, [1, 0.5])
        np.testing.assert_allclose(separate, [0, 0.5])

    def test_randomization_cannot_beat_shared_minimum_in_expectation(self):
        rng = np.random.default_rng(9)
        costs = rng.uniform(size=(100, 2, 7))
        shared, separate = bounds(costs)
        probabilities = rng.dirichlet(np.ones(7), size=100)
        randomized = (probabilities * costs.mean(axis=1)).sum(axis=1)
        self.assertTrue(np.all(separate <= shared))
        self.assertTrue(np.all(shared <= randomized))
