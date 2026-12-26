"""Run Experiment 001 locally with a single NumPy dependency."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .controller import Controller
from .experiment import ACTIONS, BUDGET, PREVIEW_PRICE, SENSOR_PRICE, evaluate_pool, search_rules
from .report import episode_row, markdown, rule_rows, score_episode, summarize, write_csv
from .tasks import FAMILIES


def run(out: Path, seed=42, search=8, fit=48, test=64):
    if seed < 0 or min(search, fit, test) <= 0:
        raise ValueError("Use a nonnegative seed and positive pool sizes.")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"{out} is not empty. Choose a new output directory.")

    rule, scores = search_rules(search, seed)
    development = evaluate_pool("fit", fit, seed, rule)
    controller = Controller(development, seed)
    held_out = evaluate_pool("test", test, seed, rule)
    rows = [score_episode(row, controller) for row in held_out]
    summary = summarize(rows, seed)
    summary.update(
        config=dict(seed=seed, search=search, fit=fit, test=test, k=controller.k,
                    sensor_price=SENSOR_PRICE, preview_price=PREVIEW_PRICE,
                    scalar_update_budget=BUDGET),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        branch_counts=dict(search=search * len(FAMILIES) * len(scores),
                           fit=len(development) * len(ACTIONS),
                           test=len(held_out) * len(ACTIONS)),
        rule=asdict(rule),
        fixed=ACTIONS[controller.fixed],
    )
    write_csv(out / "rules.csv", rule_rows(scores))
    write_csv(out / "fit.csv", [episode_row(r) for r in development])
    write_csv(out / "episodes.csv", rows)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    report = markdown(summary)
    (out / "report.md").write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/pilot"),
                        help="New or empty directory for report and raw data")
    parser.add_argument("--seed", type=int, default=42, help="Nonnegative root seed")
    parser.add_argument("--quick", action="store_true", help="Small smoke test only")
    args = parser.parse_args()
    sizes = dict(search=1, fit=4, test=3) if args.quick else {}
    try:
        print(run(args.out, args.seed, **sizes))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
