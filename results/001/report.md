# Experiment 001 · Run report

Seed **42** · 8 search, 48 fit and 64 test draws per family.

Search selected **rms** with step size 0.04 and decay 0.0. The development set selected **grow+rule** as the fixed intervention.

## Policy scores

Lower is better. Cost adds sensor and preview charges to mean squared error. Wave is the unseen family. Hindsight uses test labels and provides a lower bound.

| Policy | Familiar MSE | Familiar cost | Wave MSE | Wave cost |
| --- | ---: | ---: | ---: | ---: |
| continue | 0.68760 | 0.68760 | 0.52271 | 0.52271 |
| fixed | 0.46240 | 0.46240 | 0.52831 | 0.52831 |
| uniform | 0.63603 | 0.65746 | 0.52699 | 0.54842 |
| loss_only | 0.31858 | 0.36076 | 0.52312 | 0.52547 |
| shuffled | 0.46217 | 0.46217 | 0.52831 | 0.52831 |
| direct | 0.22008 | 0.26930 | 0.52735 | 0.63751 |
| diagnosis | 0.21797 | 0.26797 | 0.53510 | 0.64526 |
| preview | 0.21555 | 0.26289 | 0.52401 | 0.55104 |
| hindsight | 0.20460 | 0.22960 | 0.48526 | 0.48526 |

## Paired cost differences

Negative values favor the first policy. Intervals use 5,000 bootstrap resamples of whole test draws, conditional on a single fitting run.

| Contrast | Mean | 95% interval |
| --- | ---: | ---: |
| diagnosis − direct | -0.00133 | [-0.00397, +0.00000] |
| preview − direct | -0.00640 | [-0.00981, -0.00339] |
| preview − direct (sensor pair) | -0.05796 | [-0.06781, -0.04933] |
| direct − fixed | -0.19310 | [-0.20667, -0.17936] |

## Mean cost by task

| Family | Fixed | Direct | Diagnosis | Preview | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: |
| hinges | 0.21646 | 0.21646 | 0.21646 | 0.23447 | 0.15967 |
| slow | 0.03426 | 0.00984 | 0.00984 | 0.02984 | 0.00948 |
| product | 0.17590 | 0.00682 | 0.00682 | 0.02682 | 0.00682 |
| conflict | 0.10230 | 0.00445 | 0.00436 | 0.02394 | 0.00300 |
| missing | 1.12273 | 0.16310 | 0.15349 | 0.17349 | 0.15349 |
| noise | 1.12273 | 1.21512 | 1.21684 | 1.08881 | 1.04515 |
| wave | 0.52831 | 0.63751 | 0.64526 | 0.55104 | 0.48526 |

All **64** paired draws passed the identical-history check. Family accuracy across the six familiar tasks was **82.8%**. Ties use the first family in generator order.

[Test episodes](episodes.csv) · [Controller fit data](fit.csv) · [Update search](rules.csv) · [Run metadata and scores](summary.json)
