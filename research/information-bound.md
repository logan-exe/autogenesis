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

| Decision rule | Mean cost on 64 pairs |
| --- | ---: |
| Direct prediction from the common history | 0.68911 |
| Best common action in hindsight | 0.68517 |
| Learned policy with a paid preview | **0.63115** |
| Best separate actions in hindsight, with free knowledge | 0.59932 |

The preview policy beats the common-action bound by **0.05402** after paying 0.02. The direct policy is already within 0.00395 of that bound. On these pairs, giving a controller one more measurement has more room to help than replacing its classifier with a better one.

The sensor here is unusually informative by construction. This result concerns the archived pairs, prices and finite action set. The bound changes when an action can cheaply detect the decoy internally or the observations are even slightly distinguishable. A different target distribution could erase the practical benefit.

## Verify the arithmetic

From the repository root, run the following.

```bash
python -m scripts.pair_bound results/001
```

The [analysis](../scripts/pair_bound.py) reads the raw branch errors and the recorded deployment price. It checks that paired diagnostics and blind decisions match before computing either minimum. [Unit tests](../tests/test_bound.py) cover common and conflicting minimizers and randomized policies.
