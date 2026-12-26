# Building the learning loop in C17

Autogenesis runs the whole study in one CPU process. We implement the forward pass, gradient calculation, update rules, controller, bootstrap and graphics in C. The core uses the C standard library and system math functions. The command-line tool uses the platform's directory creation call for new runs.

## Trace one decision

| Stage | Source | What to inspect |
| --- | --- | --- |
| Draw a task | [tasks.c](../src/tasks.c) | `generate` builds independent streams for data splits and parameter initialization. |
| Train and fork | [network.c](../src/network.c) | `model_fork` moves the skip weights past new units and initializes their output weights to zero. |
| Check derivatives | [autodiff.c](../src/autodiff.c) | `ad_backward` accumulates the gradient through shared operands. |
| Compare repairs | [experiment.c](../src/experiment.c) | `intervene` divides the scalar update budget by the trainable parameter count. |
| Choose an action | [controller.c](../src/controller.c) | `decide` receives the training signals. Only the preview policy uses the additional sensor statistic. |
| Evaluate | [study.c](../src/study.c) | `valid_pairs` checks for information leaks. `aggregate` calculates bounds and paired differences. |
| Inspect output | [report.c](../src/report.c) · [figures.c](../src/figures.c) | CSV, JSON, Markdown and SVG are written from the same study. |

### Memory and gradients

A model stores its active scalar parameters in one array. Each hidden unit has five consecutive values. Linear coefficients follow the active units. A fork owns a complete copy of the parameters, so one branch cannot accidentally update a sibling. The network uses fixed capacity for up to six hidden units and seven linear coefficients. This makes the experiment's resource limit explicit. Arbitrary topology changes would need new storage and different tests.

The training loop uses hand-derived batch gradients. A second implementation, a [128-node scalar reverse-mode tape](../include/autodiff.h), independently differentiates a single example's squared error. Its operations are addition, multiplication and ReLU. Recording an invalid operand or exceeding capacity fails the tape until reset. [The gradient audit](../tests/test_autodiff.c) compares both paths for nine model variants. [Finite differences](../tests/test_network.c) give a third check.

The runner allocates the study once and reuses it for each refit. A fitted controller borrows the fit rows until it is freed. The optimizer works in bounded arrays and allocates no memory per step.

## Reproducing the migration

The original [Python reference](https://github.com/logan-exe/autogenesis/tree/python-v0.1.0) used NumPy's random generator. The native code uses SplitMix64, unbiased bounded draws and Box–Muller normals. Seed 42 names one run **within** each implementation. It produces different tasks, shuffles, winning rules and bootstrap samples across implementations.

The [reference test](../tests/test_reference.c) separates numerical equivalence from random sampling.

1. **Train on identical inputs.** [product.txt](../tests/data/product.txt) freezes the NumPy pilot's product task from the fit pool, index 0, seed 42. It contains the original learning rate, two initial weight rows, four candidate growth rows, 96 training examples and 96 validation examples. Example columns are `u v context target sensor`. Growth resets the last weight of each new unit to zero. The C code uses the archived RMS update with step size 0.04 and decay 0 and checks the six diagnostics, preview and seven validation errors against [fit.csv](../results/001/fit.csv) within absolute tolerance 1e-10.
2. **Replay policy decisions.** Fit the native controller on all 288 archived rows. Replay [448 evaluation rows](../results/001/episodes.csv), checking the predicted family and the deterministic policy choices and costs. The expected cost of the uniform random policy is exact. The random permutation of the shuffled-label control is generator-specific and excluded from this replay.
3. **Generate fresh data.** [The native study](../results/001-c/report.md) and [eight refits](../results/001-c/replications.csv) test the same hypotheses on new draws. Keep their scores separate from the [original report](../results/001/report.md). Compiler settings and math libraries can change the last few bits of floating-point values. Avoid fast-math when comparing results.

For a verbose replay from a CMake build, run `ctest --test-dir build -V -R reference`.

## Check memory safety

The CI workflow runs the native test suite with GCC and Clang and includes a Clang sanitizer job. To repeat the latter locally with a supported compiler, run the following from the project root.

```sh
cmake -S . -B build/sanitize -DCMAKE_BUILD_TYPE=Debug -DAG_SANITIZE=ON
cmake --build build/sanitize --parallel
UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build/sanitize --output-on-failure
./build/sanitize/autogenesis --quick --out runs/sanity
```

The generated CSVs and plots are reproducible inputs to review. Only publish a run after all control checks pass. A failed write can leave a partial directory. The CLI refuses to reuse it.
