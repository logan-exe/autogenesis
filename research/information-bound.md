# What identical histories cost

This analysis was added after the pilot. It sharpens the information check in the [original design](protocol.md). It uses only the two sensor tasks and the seven actions available in Experiment 001.

## The question

Suppose a controller knows how much **every** intervention will cost on **both** members of a pair. It gets to choose a different action for each new pair, but it cannot tell which member it faces. Can a real controller with a 12-reading preview beat even that advantage?

## A lower bound for a blind decision

For draw $i$, let $C_{i,U}(a)$ and $C_{i,D}(a)$ be the realized test costs of action $a$ on the useful and decoy sensor tasks. Each includes the deployment price where applicable. The observed history is identical in the two conditions. We weight them equally.

A deterministic controller restricted to that history must pick one common action. Its cost averaged over the two conditions is at least

$$
B_i = \min_a \frac{C_{i,U}(a) + C_{i,D}(a)}{2}.
$$

A randomized policy with the same action distribution in both conditions has expected cost equal to a weighted average of the terms inside the minimum. Its expectation obeys the same bound. This reasoning assumes no access to the evaluation order, task identity, seed metadata or observations from other episodes. It also assumes a single decision. Probing a branch and then switching would expand the available actions.

With the condition exposed and hindsight access to costs, the lower bound becomes

$$
S_i = \frac{\min_a C_{i,U}(a) + \min_a C_{i,D}(a)}{2} \leq B_i.
$$

Equality holds if a common minimizing action exists. The gap measures the price of requiring a common action in this finite cost table. It gives an upper limit on the improvement obtainable by separating the two hindsight choices, before a preview fee.

## Observed costs

The two implementations sample different data. Each column averages over its own 64 matched pairs at seed 42.

| Decision rule | [C17 run](../results/001-c/summary.json) | [Original pilot](../results/001/summary.json) |
| --- | ---: | ---: |
| Direct prediction from the common history | 0.67387 | 0.68911 |
| Best common action in hindsight | 0.67387 | 0.68517 |
| Learned policy with a paid preview | **0.61688** | **0.63115** |
| Best separate actions in hindsight, with free knowledge | 0.58895 | 0.59932 |

In the native run, direct prediction already attains the common-action bound. Paying for the preview lowers cost by about 0.057 after the 0.02 fee. More accurate classification of the same observations cannot close that gap.

The sensor here is unusually informative by construction. This result concerns these pairs, prices and finite action set. The bound changes when an action can cheaply detect the decoy internally or the observations are even slightly distinguishable. A different target distribution could erase the practical benefit.

## Verify the arithmetic

After [building the executable](../README.md#build-and-run), run the full study with seed 42. The [study code](../src/study.c) checks the identical-history constraint, computes each minimum, and writes both bounds under `pair_costs` in `summary.json`. To verify a draw by hand, use the two rows marked `missing` and `noise` with the same index in [episodes.csv](../results/001-c/episodes.csv). Add 0.15 to each sensor MSE before comparing actions.
