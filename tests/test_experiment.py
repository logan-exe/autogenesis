"""Numerical and experimental controls for the intervention benchmark."""

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from autogenesis.controller import Controller
from autogenesis.experiment import (
    ACTIONS,
    BUDGET,
    PRICES,
    design,
    evaluate_pool,
    intervene,
    prepare,
    search_rules,
)
from autogenesis.network import Network, Rule, library
from autogenesis.tasks import FAMILIES, TRANSFER, generate


SEED = 73
RULE = Rule(0.04, 0.8, "rms")


class NetworkTests(unittest.TestCase):
    def test_gradient_matches_central_differences_with_extra_inputs(self):
        task = generate("product", "fit", 0, SEED)
        model = Network.start(task.init).fork(task.growth, extra=3)
        x, y = design(task.train, "products"), task.train.y
        # Stay on one side of every ReLU kink throughout each perturbation.
        eps = 1e-6
        activations = x[:, :4] @ model.hidden[:, :4].T
        self.assertGreater(np.abs(activations).min(), eps * np.abs(x).max())
        numerical = []
        for array in (model.hidden, model.skip):
            for index in np.ndindex(array.shape):
                original = array[index]
                array[index] = original + eps
                plus = model.loss(x, y)
                array[index] = original - eps
                minus = model.loss(x, y)
                array[index] = original
                numerical.append((plus - minus) / (2 * eps))
        assert_allclose(model.gradient(x, y), numerical, rtol=1e-5, atol=1e-8)

    def test_forks_preserve_predictions_and_own_their_parameters(self):
        state = prepare("hinges", "fit", 0, SEED)
        task, base = state.task, state.model
        before = base.forward(design(task.test))[0]
        for action, grow, extra in [
            ("grow", True, 0),
            ("sensor", False, 1),
            ("products", False, 3),
        ]:
            with self.subTest(action=action):
                child = base.fork(task.growth, grow=grow, extra=extra)
                self.assertGreater(child.size, base.size)
                assert_allclose(child.forward(design(task.test, action))[0], before, atol=1e-14)
                self.assertFalse(np.shares_memory(base.hidden, child.hidden))
                self.assertFalse(np.shares_memory(base.skip, child.skip))
                child.train(design(task.train, action), task.train.y, RULE, 2)
                assert_array_equal(base.forward(design(task.test))[0], before)

    def test_same_seed_reproduces_branches_in_any_order(self):
        state = prepare("conflict", "test", 1, SEED)
        first = intervene(state, "grow+rule", RULE)
        intervene(state, "sensor", RULE)
        intervene(state, "grow", RULE)
        second = intervene(state, "grow+rule", RULE)
        assert_array_equal(first.model.hidden, second.model.hidden)
        assert_array_equal(first.model.skip, second.model.skip)

    def test_selected_update_rule_only_affects_the_two_rule_branches(self):
        state = prepare("hinges", "test", 0, SEED)
        for action in ACTIONS:
            with self.subTest(action=action):
                frozen = intervene(state, action, Rule(0))
                active = intervene(state, action, RULE)
                if action in ("rule", "grow+rule"):
                    before = state.model.forward(design(state.task.train))[0]
                    after = frozen.model.forward(design(state.task.train))[0]
                    assert_allclose(after, before, atol=1e-14)
                    self.assertFalse(np.array_equal(frozen.model.skip, active.model.skip))
                else:
                    assert_array_equal(frozen.model.hidden, active.model.hidden)
                    assert_array_equal(frozen.model.skip, active.model.skip)

    def test_dispatch_respects_parameter_update_budget(self):
        state = prepare("slow", "fit", 0, SEED)
        for action in ACTIONS:
            with self.subTest(action=action):
                branch = intervene(state, action, RULE)
                cost = branch.steps * branch.model.size
                self.assertLessEqual(cost, BUDGET)
                if action == "keep":
                    self.assertEqual(branch.steps, 0)
                    assert_array_equal(branch.model.hidden, state.model.hidden)
                    assert_array_equal(branch.model.skip, state.model.skip)
                else:
                    self.assertGreater(cost + branch.model.size, BUDGET)
        with self.assertRaises(ValueError):
            intervene(state, "unknown", RULE)


class SplitTests(unittest.TestCase):
    def test_seed_pool_and_episode_index_select_distinct_streams(self):
        reference = generate("slow", "fit", 0, SEED)
        alternatives = [
            generate("slow", "search", 0, SEED),
            generate("slow", "test", 0, SEED),
            generate("slow", "fit", 1, SEED),
            generate("slow", "fit", 0, SEED + 1),
        ]
        for other in alternatives:
            self.assertFalse(np.array_equal(reference.train.x, other.train.x))
            self.assertFalse(np.array_equal(
                reference.init.generate_state(4), other.init.generate_state(4)
            ))
        replay = generate("slow", "fit", 0, SEED)
        for split in ("train", "validation", "test"):
            assert_array_equal(getattr(reference, split).y, getattr(replay, split).y)
        self.assertFalse(np.array_equal(reference.train.x, reference.validation.x))
        n = len(reference.train.x)
        self.assertFalse(np.array_equal(reference.train.x, reference.test.x[:n]))

    def test_rule_search_uses_search_validation_only(self):
        winner, scores = search_rules(1, SEED)
        self.assertEqual(set(scores), set(library()))
        self.assertEqual(scores[winner], min(scores.values()))
        losses = []
        for family in FAMILIES:
            state = prepare(family, "search", 0, SEED)
            branch = intervene(state, "rule", winner)
            losses.append(branch.score(state.task.validation))
        self.assertAlmostEqual(scores[winner], np.mean(losses))

    def test_fit_uses_validation_and_evaluation_uses_test(self):
        for pool, split in [("fit", "validation"), ("test", "test")]:
            rows = evaluate_pool(pool, 1, SEED, RULE)
            expected = [*FAMILIES, TRANSFER] if pool == "test" else FAMILIES
            self.assertCountEqual((r.family for r in rows), expected)
            for row in rows:
                state = prepare(row.family, pool, row.index, SEED)
                data = getattr(state.task, split)
                assert_array_equal(row.features, state.features)
                for action in ("keep", "grow", "rule", "sensor"):
                    branch = intervene(state, action, RULE)
                    pred = branch.model.forward(design(data, action))[0]
                    mse = np.mean((pred - data.y) ** 2)
                    self.assertAlmostEqual(row.mse[ACTIONS.index(action)], mse)
        with self.assertRaises(ValueError):
            evaluate_pool("search", 1, SEED, RULE)


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = evaluate_pool("fit", 1, SEED, RULE)
        cls.pair = [r for r in cls.fit if r.family in ("missing", "noise")]

    def test_only_sensor_intervention_breaks_paired_symmetry(self):
        left, right = self.pair
        assert_array_equal(left.features, right.features)
        self.assertNotEqual(left.preview, right.preview)
        non_sensor = [a != "sensor" for a in ACTIONS]
        assert_allclose(left.mse[non_sensor], right.mse[non_sensor])
        self.assertNotEqual(left.mse[ACTIONS.index("sensor")], right.mse[ACTIONS.index("sensor")])

    def test_preview_reads_only_the_first_twelve_training_values(self):
        state = prepare("missing", "fit", 0, SEED)
        train = state.task.train
        sensor = train.sensor.copy()
        sensor[12:] = np.nan
        partial = replace(train, sensor=sensor)
        task = replace(state.task, train=partial)
        self.assertEqual(state.preview(), replace(state, task=task).preview())
        residual = train.y[:12] - state.model.forward(design(train)[:12])[0]
        expected = sensor[:12] @ residual / (np.linalg.norm(sensor[:12]) * np.linalg.norm(residual))
        self.assertAlmostEqual(state.preview(), expected)

    def test_blind_policy_keeps_ties_and_preview_is_opt_in(self):
        controller = Controller(self.fit, SEED, k=1)
        expected = np.mean([row.mse for row in self.pair], axis=0) + PRICES
        for row in self.pair:
            blind, family = controller.choose(row.features)
            self.assertNotIn("preview", blind)
            self.assertEqual(blind["direct"], expected.argmin())
            paid, prediction = controller.choose(row.features, row.preview)
            self.assertEqual(paid.pop("preview"), (row.mse + PRICES).argmin())
            self.assertEqual((paid, prediction), (blind, family))

    def test_shuffling_preserves_label_counts_and_fixed_baseline(self):
        controller = Controller(self.fit, SEED)
        assert_array_equal(controller.shuffled.sum(axis=0), controller.labels.sum(axis=0))
        assert_array_equal(controller.shuffled, Controller(self.fit, SEED).shuffled)
        expected = np.mean([r.mse for r in self.fit], axis=0) + PRICES
        self.assertEqual(controller.fixed, expected.argmin())
