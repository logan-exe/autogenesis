"""Repeat search, fitting and evaluation with eight fresh random seeds."""

import argparse
import csv
import json
from pathlib import Path

from autogenesis.__main__ import run
from autogenesis.report import write_csv
from autogenesis.tasks import TRANSFER


def replicate(root):
    rows = []
    for seed in range(101, 109):
        out = root / str(seed)
        run(out, seed=seed)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        scores = summary["metrics"]
        with (out / "episodes.csv").open(encoding="utf-8") as f:
            episodes = [r for r in csv.DictReader(f) if r["family"] != TRANSFER]
        rows.append({
            "seed": seed,
            **summary["rule"],
            "fixed_action": summary["fixed"],
            **{p: scores["familiar"][p]["cost"]
               for p in ("fixed", "direct", "diagnosis", "preview")},
            **{p: delta["mean"] for p, delta in summary["intervals"].items()},
            "disagreements": sum(
                r["choice_direct"] != r["choice_diagnosis"] for r in episodes
            ),
            **{f"wave_{p}": scores[TRANSFER][p]["cost"]
               for p in ("fixed", "direct", "diagnosis", "preview")},
        })
        print(f"Completed seed {seed}", flush=True)
    write_csv(root / "replications.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/replications"))
    replicate(parser.parse_args().out)
