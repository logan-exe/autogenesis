# Experiment 001 · C17 run

Seed **42** · 8 search, 48 fit and 64 test draws per family.

Search selected **rms** with step size 0.04 and decay 0.8. The fixed policy uses **grow+rule**. Diagnosis and direct prediction differed on **2 of 384** familiar cases.

## Policy scores

Lower is better. Cost adds sensor and preview charges to MSE. Wave is held out. Hindsight uses final scores.

| Policy | Familiar MSE | Familiar cost | Wave MSE | Wave cost |
| --- | ---: | ---: | ---: | ---: |
| continue | 0.67768 | 0.67768 | 0.49126 | 0.49126 |
| fixed | 0.43503 | 0.43503 | 0.38449 | 0.38449 |
| uniform | 0.62077 | 0.64220 | 0.47172 | 0.49315 |
| loss_only | 0.29942 | 0.34278 | 0.39286 | 0.39990 |
| shuffled | 0.43503 | 0.43503 | 0.38449 | 0.38449 |
| direct | 0.19154 | 0.24154 | 0.49550 | 0.64550 |
| diagnosis | 0.19135 | 0.24135 | 0.49550 | 0.64550 |
| preview | 0.18905 | 0.23561 | 0.50095 | 0.54204 |
| hindsight | 0.18501 | 0.21001 | 0.34996 | 0.34996 |

## Paired differences

Negative values favor the first policy. Intervals resample whole test draws 5,000 times conditional on this fit.

| Contrast | Mean | 95% interval |
| --- | ---: | ---: |
| diagnosis_minus_direct | -0.00019 | [-0.00079, +0.00020] |
| preview_minus_direct | -0.00593 | [-0.00777, -0.00384] |
| preview_minus_direct_pairs | -0.05700 | [-0.06222, -0.05098] |
| direct_minus_fixed | -0.19349 | [-0.20794, -0.17974] |

## Mean cost by task

| Family | Fixed | Direct | Diagnosis | Preview | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: |
| hinges | 0.07683 | 0.07840 | 0.07683 | 0.09683 | 0.06177 |
| slow | 0.03446 | 0.01271 | 0.01312 | 0.03271 | 0.01005 |
| product | 0.12557 | 0.00733 | 0.00733 | 0.02733 | 0.00733 |
| conflict | 0.08220 | 0.00306 | 0.00306 | 0.02306 | 0.00299 |
| missing | 1.14556 | 0.15358 | 0.15358 | 0.17358 | 0.15358 |
| noise | 1.14556 | 1.19417 | 1.19417 | 1.06017 | 1.02433 |
| wave | 0.38449 | 0.64550 | 0.64550 | 0.54204 | 0.34996 |

All 64 pairs passed the identical-history check. Across familiar tasks family prediction accuracy was 83.1%.

On the sensor pairs, the best shared action in hindsight costs 0.67387. The best separate actions cost 0.58895. The paid preview costs 0.61688.

[Test data](episodes.csv) · [Fit data](fit.csv) · [Rule search](rules.csv) · [Summary](summary.json) · [Sensor chart](preview.svg)
