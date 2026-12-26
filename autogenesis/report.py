"""Paired policy evaluation and auditable tables for Experiment 001."""

import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .controller import Controller
from .experiment import ACTIONS, FEATURES, PREVIEW_PRICE, PRICES, Episode
from .tasks import FAMILIES, TRANSFER

PAIRS = ("missing", "noise")
POLICIES = (
    "continue", "fixed", "uniform", "loss_only", "shuffled",
    "direct", "diagnosis", "preview", "hindsight",
)


def write_csv(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rule_rows(scores):
    return [
        {**asdict(rule), "validation_mse": float(score)}
        for rule, score in sorted(scores.items(), key=lambda item: item[1])
    ]


def episode_row(row):
    return {
        "index": row.index, "family": row.family,
        **dict(zip(FEATURES, row.features)), "preview_signal": row.preview,
        **{f"mse_{key}": score for key, score in zip(ACTIONS, row.mse)},
    }


def score_episode(row: Episode, controller: Controller):
    choices, diagnosis = controller.choose(row.features, row.preview)
    costs = row.mse + PRICES
    choices["hindsight"] = costs.argmin()
    result = {**episode_row(row), "predicted_family": diagnosis}
    for name, choice in choices.items():
        fee = PREVIEW_PRICE if name == "preview" else 0.0
        result[f"choice_{name}"] = ACTIONS[choice]
        result[f"cost_{name}"] = float(costs[choice]) + fee
    result["cost_uniform"] = float(costs.mean())
    return result


def verify_pairs(rows):
    signals = [*FEATURES, "predicted_family"] + [
        f"choice_{p}" for p in POLICIES if p not in ("preview", "uniform", "hindsight")
    ]
    groups = {f: {} for f in PAIRS}
    for row in rows:
        if row["family"] in PAIRS:
            groups[row["family"]][row["index"]] = tuple(row[key] for key in signals)
    if not groups["missing"] or groups["missing"] != groups["noise"]:
        raise ValueError("Identical-history control failed. Do not interpret results.")
    return len(groups["missing"])


def paired_interval(rows, first, second, seed):
    """Resample index blocks, so coupled tasks stay together."""
    blocks = {}
    for r in rows:
        difference = r[f"cost_{first}"] - r[f"cost_{second}"]
        blocks.setdefault(r["index"], []).append(difference)
    means = np.array([np.mean(v) for v in blocks.values()])
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(means, size=(5000, len(means))).mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {"mean": float(means.mean()), "low": float(low), "high": float(high)}


def average(rows, policy):
    def raw(r):
        if policy == "uniform":
            return np.mean([r[f"mse_{a}"] for a in ACTIONS])
        return r["mse_" + r[f"choice_{policy}"]]

    return {
        "cost": float(np.mean([r[f"cost_{policy}"] for r in rows])),
        "mse": float(np.mean([raw(r) for r in rows])),
    }


def summarize(rows, seed):
    count = verify_pairs(rows)
    main = [r for r in rows if r["family"] in FAMILIES]
    paired = [r for r in main if r["family"] in PAIRS]
    metrics = {"familiar": {p: average(main, p) for p in POLICIES}}
    for family in (*FAMILIES, TRANSFER):
        subset = [r for r in rows if r["family"] == family]
        metrics[family] = {p: average(subset, p) for p in POLICIES}
    return {
        "matched_pairs": count,
        "family_accuracy": float(np.mean([
            r["predicted_family"] == r["family"] for r in main
        ])),
        "metrics": metrics,
        "intervals": {
            "diagnosis_minus_direct": paired_interval(main, "diagnosis", "direct", seed),
            "preview_minus_direct": paired_interval(main, "preview", "direct", seed),
            "preview_minus_direct_pairs": paired_interval(paired, "preview", "direct", seed),
            "direct_minus_fixed": paired_interval(main, "direct", "fixed", seed),
        },
    }


def markdown(summary):
    metrics = summary["metrics"]
    config = summary["config"]
    rule = summary["rule"]
    lines = [
        "# Experiment 001 · Run report", "",
        f"Seed **{config['seed']}** · {config['search']} search, {config['fit']} fit "
        f"and {config['test']} test draws per family.", "",
        f"Search selected **{rule['transform']}** with step size {rule['rate']} "
        f"and decay {rule['decay']}. The development set selected "
        f"**{summary['fixed']}** as the fixed intervention.", "",
        "## Policy scores", "",
        "Lower is better. Cost adds sensor and preview charges to mean squared error. "
        "Wave is the unseen family. Hindsight uses test labels and provides a lower bound.", "",
        "| Policy | Familiar MSE | Familiar cost | Wave MSE | Wave cost |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for p in POLICIES:
        values = [metrics[g][p][m] for g in ("familiar", TRANSFER) for m in ("mse", "cost")]
        lines.append(f"| {p} | " + " | ".join(f"{v:.5f}" for v in values) + " |")
    lines += [
        "", "## Paired cost differences", "",
        "Negative values favor the first policy. Intervals use 5,000 bootstrap "
        "resamples of whole test draws, conditional on a single fitting run.", "",
        "| Contrast | Mean | 95% interval |", "| --- | ---: | ---: |",
    ]
    for key, delta in summary["intervals"].items():
        name = key.replace("_minus_", " − ").replace("_pairs", " (sensor pair)")
        lines.append(f"| {name} | {delta['mean']:+.5f} | "
                     f"[{delta['low']:+.5f}, {delta['high']:+.5f}] |")
    lines += [
        "", "## Mean cost by task", "",
        "| Family | Fixed | Direct | Diagnosis | Preview | Hindsight |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for family in (*FAMILIES, TRANSFER):
        scores = [metrics[family][p]["cost"]
                  for p in ("fixed", "direct", "diagnosis", "preview", "hindsight")]
        lines.append(f"| {family} | " + " | ".join(f"{v:.5f}" for v in scores) + " |")
    lines += [
        "", f"All **{summary['matched_pairs']}** paired draws passed the identical-history "
        f"check. Family accuracy across the six familiar tasks was "
        f"**{summary['family_accuracy']:.1%}**. Ties use the first family in generator order.",
        "", "[Test episodes](episodes.csv) · [Controller fit data](fit.csv) · "
        "[Update search](rules.csv) · [Run metadata and scores](summary.json)", "",
    ]
    return "\n".join(lines)
