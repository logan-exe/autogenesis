# How Experiment 001 works

[Design before implementation](protocol.md) · [Generator](../src/tasks.c) · [Network](../src/network.c) · [Interventions](../src/experiment.c) · [Controller](../src/controller.c) · [Scoring](../src/study.c)

## 1. Generate a learner and its environment

Each episode starts with a new problem and a new two-unit ReLU network. Each example has visible features $u,v$ drawn independently and uniformly from $[-\sqrt{3},\sqrt{3}]$ and a balanced sign $c$ giving the context. Write $s=u\cos\theta+v\sin\theta$ for a random projection, with $\theta$ drawn once per problem uniformly around the circle. An episode-specific amplitude between 0.8 and 1.2 scales the target, then independent Gaussian noise of standard deviation 0.04 is added.

| Family | Target before scaling and jitter | Challenge |
| --- | --- | --- |
| `hinges` | $\lvert u\rvert + \lvert v\rvert - \sqrt{3}$ | Piecewise linear surface with two bends |
| `slow` | $s$ | The initial learning rate is multiplied by 0.015 |
| `product` | $uv$ | Multiplicative interaction |
| `conflict` | $cs$ | Two sequential contexts reverse the target |
| `missing` | $0.5s+z$ | An optional channel measures the latent standard normal $z$ |
| `noise` | $0.5s+z$ | The channel returns an independent standard normal |
| `wave` | $\sin(3s)$ | Unseen task, reserved for transfer evaluation |

Each draw contains 96 training, 96 validation and 384 test examples. Only the useful condition exposes $z$ through the optional channel. Within each sensor pair, all other arrays, initial weights and growth draws match exactly. The remaining families also have a decoy channel. A family identifies a generator, which may admit several effective repairs.

The network sums a linear skip connection and a one-hidden-layer ReLU predictor. The initial 14 trainable scalars comprise two units with three inputs, a bias and an outgoing weight each, plus a four-parameter linear skip. ReLU weights start as independent centered normals of standard deviation 0.35. The skip starts at zero.

## 2. Save the decision point

Use 24 full-batch gradient steps on mean squared error. The initial rate is uniform on [0.045, 0.085] before the slow-task adjustment. In the conflict task, train on the positive context for 12 steps, then the negative context for 12. Both contexts are available for diagnostics and subsequent training. This measures a response to interference with replay access. It does not measure long-term retention.

The controller gets six scalars computed from training examples only.

- Full training MSE at steps 0, 12 and 24.
- Final gradient norm before clipping.
- Maximum absolute mean residual product with one of $uv,cu,cv$.
- Maximum absolute mean residual product with one of the two centered absolute coordinates.

The last two diagnostics encode knowledge of the task design. This gives the learner a head start on the familiar families. The preview policy gets a seventh scalar, the cosine similarity of the residuals and sensor values on the first 12 training examples. Previewing costs 0.02 on every episode, even if the sensor is declined.

## 3. Fork the checkpoint

Each branch owns its parameters. New units have random incoming weights and zero outgoing weights. Additional linear coefficients start at zero, preserving the initial function. All active parameters then train jointly. Each intervention gets at most 1,008 scalar parameter updates after the common prefix, using the full training set.

| Action | Change | Parameters | Steps |
| --- | --- | ---: | ---: |
| `keep` | Stop at the checkpoint | 14 | 0 |
| `continue` | Keep the original update | 14 | 72 |
| `grow` | Add four hidden units | 34 | 29 |
| `products` | Add three linear inputs $uv,cu,cv$ | 17 | 59 |
| `sensor` | Add a linear sensor input at training and inference | 15 | 67 |
| `rule` | Switch to the update selected offline | 14 | 72 |
| `grow+rule` | Add the same four units and switch update | 34 | 29 |

All updates clip the global gradient norm at 2. The rule search crosses three step sizes (0.01, 0.04, 0.16), two moving-average decays (0 and 0.8) and three transforms (identity, sign, global RMS normalization). The moving average starts at zero. RMS normalization divides by the root mean square across parameters plus $10^{-8}$. There is no second-moment accumulator. The original rule uses zero decay and the identity transform.

The ceiling measures parameter updates. It excludes feature computation, inference, optimizer arithmetic, memory and policy fitting. It cannot support claims about equal elapsed time, energy or FLOPs.

## 4. Learn which branch to use

Each pool draws distinct random streams from the root seed, pool ID, index and family. The two sensor conditions deliberately share a family stream. Each episode has separate substreams for problem parameters, data partitions, initialization and growth.

| Pool | Episodes | Branches evaluated | What the outcomes determine |
| --- | ---: | ---: | --- |
| Search | 8 × 6 | 864 | One rule minimizing average **validation** error among 18 updates on the original shape |
| Fit | 48 × 6 | 2,016 | Fixed action, standardization, neighbor reference data and per-family costs from **validation** outcomes |
| Test | 64 × 7 | 3,136 | Final scores and hindsight bound only |

The seven alternatives are evaluated offline for a paired comparison. The decision functions see pre-action features only. The `preview` policy additionally uses its paid signal. No test outcome enters the learned policies. A deployed selector would run only the chosen branch. The summary counts all 6,016 branch evaluations, including no-update branches. Search scores are aggregated by rule. Fit and test scores are saved per episode.

The action cost is MSE plus 0.15 for sensor deployment. Direct prediction averages action costs over the 11 nearest fit examples, including distance ties. Distance is Euclidean after scaling each coordinate by its fit standard deviation. Diagnosis uses the same neighbors, counts their family frequencies and multiplies that distribution by a table of fit-wide mean costs for each family and action. Both minimize predicted cost. Equal costs favor the first listed action.

The shuffled control permutes fit labels before building both the neighbor frequencies and the family table. The loss-only variant uses the first three coordinates. The preview variant reruns direct prediction with its additional coordinate. Uniform is the exact expectation over seven actions. Hindsight uses the minimum realized cost per test episode and is unavailable at decision time.

## 5. Interpret the output

The main average treats all six familiar families equally. The transfer score uses wave alone. For each contrast, the scorer computes a within-index average difference, resamples the 64 indices with replacement 5,000 times and reports the 2.5th and 97.5th percentiles. Neither changing the fitting data nor moving to another generator is covered by that interval.

For the eight subsequent refits, the entire pipeline runs again with seeds 101 through 108. The [replication table](../results/001-c/replications.csv) summarizes these exploratory checks separately from the original pilot. Floating-point results may vary with the compiler, target architecture and math library. See [native reproducibility](native.md) for the generator and reference tests.

### Audit files

- [rules.csv](../results/001-c/rules.csv) ranks the 18 settings by mean search validation MSE.
- [fit.csv](../results/001-c/fit.csv) contains the pre-action signals and all seven validation errors per fitting episode.
- [episodes.csv](../results/001-c/episodes.csv) uses the same schema with test errors and appends policy choices and costs. Join sensor pairs by `index`. The preview signal is recorded for auditing, even for policies that ignore it.
- [summary.json](../results/001-c/summary.json) records the seed, random generator, prices, branch counts, metrics and paired intervals.
