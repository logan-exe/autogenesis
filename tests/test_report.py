import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from autogenesis.__main__ import run
from autogenesis.experiment import PREVIEW_PRICE, SENSOR_PRICE
from autogenesis.report import paired_interval, verify_pairs
from autogenesis.tasks import FAMILIES


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.out = Path(cls.directory.name)
        cls.report = run(cls.out, seed=13, search=1, fit=2, test=3)
        cls.summary = json.loads((cls.out / "summary.json").read_text())
        with (cls.out / "episodes.csv").open() as f:
            cls.rows = list(csv.DictReader(f))

    def test_report_matches_outputs_and_counts(self):
        self.assertEqual(self.report, (self.out / "report.md").read_text())
        self.assertEqual(len(self.rows), 21)
        self.assertEqual(self.summary["matched_pairs"], 3)
        self.assertEqual(self.summary["branch_counts"], dict(search=108, fit=84, test=147))

    def test_prices_and_held_out_family(self):
        raw = []
        for row in self.rows:
            action = row["choice_preview"]
            mse = float(row[f"mse_{action}"])
            expected = mse + PREVIEW_PRICE + SENSOR_PRICE * (action == "sensor")
            self.assertAlmostEqual(float(row["cost_preview"]), expected)
            self.assertLessEqual(float(row["cost_hindsight"]), expected)
            if row["family"] in FAMILIES:
                raw.append(mse)
        metric = self.summary["metrics"]["familiar"]["preview"]
        self.assertAlmostEqual(metric["mse"], np.mean(raw))

    def test_leakage_trips_negative_control(self):
        rows = [r.copy() for r in self.rows]
        next(r for r in rows if r["family"] == "missing")["choice_direct"] = "leak"
        with self.assertRaisesRegex(ValueError, "Identical-history"):
            verify_pairs(rows)

    def test_paired_bootstrap_keeps_siblings_together(self):
        rows = [
            dict(index=i, cost_a=a, cost_b=b)
            for i in range(6) for a, b in [(0, 1), (1, 0)]
        ]
        self.assertEqual(paired_interval(rows, "a", "b", 42), dict(mean=0, low=0, high=0))

    def test_protect_outputs_and_require_valid_counts(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            run(self.out)
        with self.assertRaisesRegex(ValueError, "positive"):
            run(self.out, fit=0)
