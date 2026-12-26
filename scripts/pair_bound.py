"""Hindsight lower bounds for controllers with and without the sensor preview."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from autogenesis.experiment import ACTIONS
from autogenesis.report import verify_pairs


def bounds(costs):
    """Input axes are draw, sensor condition and available action."""
    shared = costs.mean(axis=1).min(axis=1)
    separate = costs.min(axis=2).mean(axis=1)
    return shared, separate


def analyze(directory):
    with (directory / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    verify_pairs(rows)
    config = json.loads((directory / "summary.json").read_text())["config"]
    paired = {
        (int(r["index"]), r["family"]): r
        for r in rows if r["family"] in ("missing", "noise")
    }
    pairs = [
        [paired[i, "missing"], paired[i, "noise"]] for i in range(config["test"])
    ]
    prices = [config["sensor_price"] if a == "sensor" else 0.0 for a in ACTIONS]
    costs = np.array([
        [[float(r[f"mse_{a}"]) for a in ACTIONS] for r in pair] for pair in pairs
    ]) + prices
    shared, separate = bounds(costs)
    paid = np.mean([float(r["cost_preview"]) for pair in pairs for r in pair])
    return {
        "shared_action_lower_bound": float(shared.mean()),
        "separate_actions_lower_bound": float(separate.mean()),
        "information_gap": float((shared - separate).mean()),
        "preview_cost": float(paid),
        "advantage_over_shared_bound": float(shared.mean() - paid),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, default=Path("results/001"), nargs="?")
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
