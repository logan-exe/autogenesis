"""Render the README's prediction surface and preview distributions as SVG."""

import csv
from pathlib import Path

import numpy as np

from autogenesis.experiment import intervene, prepare
from autogenesis.network import Rule

ROOT = Path(__file__).resolve().parents[1]
INK, MINT, CORAL = "#0a1424", "#61fbd5", "#ffac85"
WHITE, MUTED = "#f2f8fc", "#abbaD0"


def save(name, height, title, elements):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
        f'viewBox="0 0 1200 {height}" role="img">',
        f"<title>{title}</title>",
        f'<rect width="1200" height="{height}" rx="18" fill="{INK}"/>',
        *elements, '</svg>', '',
    ]
    (ROOT / "docs" / f"{name}.svg").write_text("\n".join(svg), encoding="utf-8")


def label(x, y, text, size=20, color=WHITE, weight=400, anchor="start", mono=False):
    family = "monospace" if mono else "Arial, Helvetica, sans-serif"
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}" font-family="{family}">'
            f'{text}</text>')


def surface():
    # First held-out product draw, c=+1. Products branch uses the original SGD rate.
    state = prepare("product", "test", 0, 42)
    model = intervene(state, "products", Rule(state.task.rate)).model
    t = np.linspace(-1.7, 1.7, 29)
    u, v = [a.ravel() for a in np.meshgrid(t, t)]
    one = np.ones_like(u)
    z = model.forward(np.column_stack([u, v, one, one, u*v, u, v]))[0]
    x = 918 + (u - v) * 72
    y = 159 + (u + v) * 26 - z * 32
    y = 159 + (y - (y.min() + y.max()) / 2) * 247 / np.ptp(y)
    points = np.column_stack([x, y]).reshape(len(t), len(t), 2)
    mesh = []
    for family in [points, points.transpose(1, 0, 2)]:
        for i, strip in enumerate(family):
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in strip)
            mesh.append(f'<polyline fill="none" stroke="url(#tint)" stroke-width="1.6" '
                        f'opacity="{1 if i % 4 == 0 else 0.64}" points="{path}"/>')
    for x, y in points[::4, ::4].reshape(-1, 2):
        mesh.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="{WHITE}"/>')
    save("surface", 350, "Autogenesis. A learned product surface from Experiment 001.", [
        '<defs><linearGradient id="tint" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop stop-color="#80acff"/><stop offset="0.65" stop-color="#61fbd5"/>'
        '<stop offset="1" stop-color="#dbffab"/></linearGradient></defs>',
        *mesh,
        label(54, 67, "NEURAL ADAPTATION    /    EXPERIMENT 001", 18, MINT, mono=True),
        label(50, 163, "Autogenesis", 86, weight=700),
        label(55, 217, "When should a neural network change?", 29, MUTED),
        f'<path d="M56 277h40" stroke="{MINT}" stroke-width="3"/>',
        label(113, 284, "Diagnosis   /   Growth   /   Learning rules", 21),
        label(917, 320, "PREDICTION SURFACE   ·   PRODUCT TASK", 16, MUTED, anchor="middle", mono=True),
    ])


def preview():
    with (ROOT / "results/001/episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    marks = [label(50, 58, "What can 12 sensor readings tell us?", 34, weight=700),
             label(50, 95, "Each dot represents a test episode. Filled dots mark the decision to use the sensor.", 22, MUTED)]
    for value in [-1, -0.5, 0, 0.5, 1]:
        y = 252 - 109 * value
        marks += [f'<path d="M104 {y}h806" stroke="#34435a" stroke-dasharray="4 5"/>',
                  label(83, y + 6, f"{value:g}", 17, MUTED, anchor="end")]
    for i, (family, name, color) in enumerate([
        ("missing", "Useful sensor", MINT), ("noise", "Decoy sensor", CORAL)
    ]):
        group = [r for r in rows if r["family"] == family]
        used = sum(r["choice_preview"] == "sensor" for r in group)
        center = 161 + 122*i
        marks += [label(960, center, name, 22, color, 700),
                  label(960, center+40, f"{used} / {len(group)}", 28, color, 700, mono=True)]
        for r in group:
            x = 110 + 12.6 * int(r["index"])
            y = 252 - 109 * float(r["preview_signal"])
            fill = color if r["choice_preview"] == "sensor" else INK
            marks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.1" '
                         f'fill="{fill}" stroke="{color}" stroke-width="1.6"/>')
    marks.append(label(110, 405, "64 paired draws   /   Vertical axis shows residual–sensor cosine similarity", 19, MUTED))
    save("preview", 438, "The policy kept 64 useful sensors and 6 decoys out of 64 attempts each.", marks)


if __name__ == "__main__":
    surface()
    preview()
