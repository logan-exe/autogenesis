<p align="center">
  <img src="results/001-c/surface.svg" width="100%" alt="Autogenesis in C17. When should a neural network change? The mesh shows the network’s learned product surface.">
</p>

<p align="center">
  <a href="https://github.com/logan-exe/autogenesis/actions/workflows/test.yml"><img src="https://github.com/logan-exe/autogenesis/actions/workflows/test.yml/badge.svg" alt="Native tests"></a>
  &nbsp; <a href="#build-and-run">Build</a> &nbsp;·&nbsp;
  <a href="results/001-c/report.md">Results</a> &nbsp;·&nbsp;
  <a href="research/methods.md">Methods</a> &nbsp;·&nbsp;
  <a href="research/native.md">C internals</a> &nbsp;·&nbsp;
  <a href="#research-notebook">Literature</a> &nbsp;·&nbsp;
  <a href="ROADMAP.md">Roadmap</a>
</p>

**Autogenesis** studies what a neural network should change when learning stalls. Should it grow new units, switch its update rule, ask for more information, or stop?

The first experiment gives a small network **seven possible interventions** at the same checkpoint. Two controllers see the same training signals. One tries to diagnose the problem before choosing a repair. The other predicts what each repair will cost.

In the C pilot, **they agreed in 382 of 384 familiar cases**. Giving the learner 12 extra observations changed the outcome much more.

## Build and run

The learner, differentiation engine, experiment runner, statistics and SVG renderer are written in **C17**. A C compiler and the system math library are enough to run the study on a CPU. The data is generated locally.

```sh
git clone https://github.com/logan-exe/autogenesis.git
cd autogenesis
cc -std=c17 -O3 -ffp-contract=off -Iinclude src/*.c -lm -o autogenesis-lab
./autogenesis-lab --out runs/pilot
```

Open `runs/pilot/report.md` for the scores. The same directory contains raw CSVs, a JSON summary and both figures. Each run requires a new directory to protect previous results.

<details>
<summary><strong>Build with CMake, run the test suite or repeat all eight fits</strong></summary>

Use CMake 3.20+ with GCC or Clang on Linux. The release build uses the same arithmetic settings as the direct compiler command.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/autogenesis --quick --out runs/smoke
./build/autogenesis --seed 42 --out runs/full
./build/autogenesis --replicate --out runs/refits
```

The quick mode checks the pipeline on tiny pools. The full run evaluates 448 test episodes. Replication repeats the entire search, fit and test process for seeds 101–108. See [the native implementation notes](research/native.md) for sanitizer builds and numerical checks.

</details>

## One training history, two explanations

Imagine two networks with identical weights, inputs, labels and errors. Both can buy an extra sensor.

- In one world, the sensor measures a hidden variable that explains the errors.
- In the other, it returns independent noise.

Every statistic computed from the original training history is identical across the pair. The direct controller bought the sensor in **all 64 cases in each world**. We then let it preview 12 readings and compare them with its errors.

![Each column is a matched pair. The preview policy used all 64 informative sensors and only 4 of the 64 decoys.](results/001-c/preview.svg)

The preview policy bought **all 64 useful sensors and only 4 decoys**. Including the preview fee, its mean cost on these pairs was **0.6169**. Even a controller given both sets of final scores in advance could only reach **0.6739** if it had to choose one common action per pair.

[Read the proof](research/information-bound.md) · [Inspect each decision](results/001-c/episodes.csv) · [See how the figures are generated](src/figures.c)

## Experiment 001 · Does explicit diagnosis help?

The study uses six synthetic regression tasks and holds back a seventh, a sinusoidal target, until evaluation. Each column averages test error plus the price of any extra observations. **Lower is better.**

| Strategy | Six familiar tasks | Unseen wave task |
| --- | ---: | ---: |
| Continue training | 0.6777 | 0.4913 |
| Best fixed action on development data | 0.4350 | **0.3845** |
| Predict from the loss curve alone | 0.3428 | 0.3999 |
| Predict each intervention's cost directly | 0.2415 | 0.6455 |
| Diagnose the task, then choose an intervention | 0.2413 | 0.6455 |
| Predict costs with a paid sensor preview | **0.2356** | 0.5420 |

**The primary question remains open.** Diagnosis reduced mean cost by about 0.00019 relative to direct prediction. The paired 95% bootstrap interval for the difference, [−0.00079, +0.00020], includes zero. Across eight fresh fits, diagnosis won six times and lost twice.

**Transfer was the main failure.** On the unseen wave task, both blind controllers bought an irrelevant sensor in all 64 cases. The best development-selected fixed action beat the direct, diagnosis and preview policies on that task in every refit. Our next experiment asks when a controller should distrust its own recommendation.

<details>
<summary><strong>What did the experiment control?</strong></summary>

- We [recorded the predictions and scoring rules](https://github.com/logan-exe/autogenesis/blob/c9a5662f68b24433f615e1f6b881b79057c19353/research/protocol.md) before implementing the original experiment.
- Each action branches from the same weights. New units and inputs start with zero outgoing coefficients, preserving the network's initial predictions.
- Each branch gets at most 1,008 scalar parameter updates. A wider model gets fewer training steps. Runtime, memory use and arithmetic costs can differ.
- Only validation outcomes guide rule search and controller fitting. The wave family appears exclusively in evaluation.
- The score adds 0.15 to mean squared error for sensor deployment and 0.02 for a preview. These are experimental assumptions. The report includes raw errors.
- All 64 identical-history pairs passed the leakage check. Bootstrap resampling keeps each pair together.

</details>

[Native pilot](results/001-c/report.md) · [Eight refits](results/001-c/replications.csv) · [Methods](research/methods.md) · [Run metadata](results/001-c/summary.json)

### How we checked the port

The [original implementation](https://github.com/logan-exe/autogenesis/tree/python-v0.1.0) and [original results](results/001/report.md) remain available. The C generator draws different examples from the same distributions. Given the same inputs, the [reference test](tests/test_reference.c) checks every branch on a fixed training problem and replays all 448 archived test rows. The random label shuffle is excluded from this comparison.

## Research notebook

| Research direction | Working today | Open question |
| --- | --- | --- |
| [Episteme · Diagnosis](research/diagnosis.md) | [Nearest-neighbor policies](src/controller.c) estimate task families and action costs. | Can the learner recognize when its own representation is inadequate? |
| [Morphogenesis · Growth](research/joint-adaptation.md) | [A two-unit network](src/network.c) can grow to six units or add predefined features. | Which structural changes preserve knowledge across a lifetime of tasks? |
| [Darwin · Learning rules](research/rule-discovery.md) | [Offline search](src/experiment.c) ranks 18 predefined update settings. | Can the system synthesize a transferable learning rule within a fixed budget? |

Prior work already combines structural and synaptic adaptation. Our focus is the **decision to intervene**. The results here cover small synthetic problems, hand-designed diagnostics and a finite menu of actions. Autonomous concept invention and optimizer synthesis remain research goals.

**Next up** &nbsp; [Experiment 002 · When should the controller abstain?](ROADMAP.md)
