<p align="center">
  <img src="docs/surface.svg" width="100%" alt="Autogenesis — When should a neural network change? The mesh shows the network's learned product surface in Experiment 001.">
</p>

<p align="center">
  <a href="https://github.com/logan-exe/autogenesis/actions/workflows/test.yml"><img src="https://github.com/logan-exe/autogenesis/actions/workflows/test.yml/badge.svg" alt="Test status"></a>
  &nbsp; <a href="#run-the-experiment">Run locally</a> &nbsp;·&nbsp;
  <a href="results/001/report.md">Results</a> &nbsp;·&nbsp;
  <a href="research/methods.md">Methods</a> &nbsp;·&nbsp;
  <a href="#research-notebook">Literature</a> &nbsp;·&nbsp;
  <a href="ROADMAP.md">Roadmap</a>
</p>

**Autogenesis** studies what a neural network should change when learning stalls. Should it grow new units, switch its update rule, ask for more information, or stop?

The first experiment gives a small network **seven possible interventions** at the same checkpoint. Two controllers see the same training signals. One tries to diagnose the problem before choosing a repair. The other predicts what each repair will cost.

**They chose the same action in 381 of 384 familiar cases.** The more interesting difference appeared when the learner could pay to see something new.

## One training history, two explanations

Imagine two networks with identical weights, inputs, labels and errors. Both can buy an extra sensor.

- In one world, the sensor measures a hidden variable that explains the errors.
- In the other, the sensor returns independent noise.

Every statistic computed from the original training history is identical across the pair. In the pilot, the direct controller bought the sensor in **63 of 64 cases in each world**. We then let it preview 12 readings and compare them with its errors.

![Each column is a matched pair. The preview policy used all 64 informative sensors and only 6 of the 64 decoys.](docs/preview.svg)

The preview policy bought **all 64 useful sensors and only 6 decoys**. Including the preview fee, its mean cost on these pairs was **0.6312**. Even a controller given both sets of final scores in advance could only reach **0.6852** if it had to choose one common action per pair.

[Read the short proof](research/information-bound.md) · [Inspect each decision](results/001/episodes.csv) · [Regenerate both figures](scripts/figures.py)

## Experiment 001 · Does explicit diagnosis help?

The pilot uses six synthetic regression tasks and holds back a seventh, a sinusoidal target, until evaluation. Each column below averages test error plus the price of any extra observations. **Lower is better.**

| Strategy | Six familiar tasks | Unseen wave task |
| --- | ---: | ---: |
| Continue training | 0.6876 | **0.5227** |
| Best fixed action on development data | 0.4624 | 0.5283 |
| Predict from the loss curve alone | 0.3608 | 0.5255 |
| Predict each intervention's cost directly | 0.2693 | 0.6375 |
| Diagnose the task, then choose an intervention | 0.2680 | 0.6453 |
| Predict costs with a paid sensor preview | **0.2629** | 0.5510 |

**The primary question remains open.** Diagnosis reduced mean cost by 0.00133 relative to direct prediction. The paired 95% bootstrap interval for the difference, [−0.00397, 0.00000], reaches zero. Across eight fresh fits, diagnosis won five times and lost three.

**Transfer was the main failure.** On the unseen wave task, both blind controllers bought an irrelevant sensor in 47 of 64 cases. The best development-selected fixed action beat all three full adaptive policies on that task in every refit. The next experiment asks when a controller should distrust its own recommendation.

<details>
<summary><strong>What did the experiment control?</strong></summary>

- We [recorded the predictions and scoring rules](https://github.com/logan-exe/autogenesis/blob/c9a5662f68b24433f615e1f6b881b79057c19353/research/protocol.md) before implementing the experiment.
- Each action branches from the same weights. New units and inputs start with zero outgoing coefficients, preserving the network's initial predictions.
- Each branch can update at most 1,008 scalar parameters in total. A wider model gets fewer training steps. This is a budget proxy. Runtime, memory use and arithmetic costs can differ.
- Rule search, controller fitting and testing use independent problem draws. Only validation outcomes guide search and fitting. The held-out wave family appears exclusively in evaluation.
- The score adds 0.15 to mean squared error for sensor deployment and 0.02 for a preview. These are experimental assumptions. The report includes raw errors.
- All 64 identical-history pairs passed the leakage check. Bootstrap resampling keeps each pair together.

</details>

[Full pilot report](results/001/report.md) · [Eight independent refits](results/001/replications.csv) · [Detailed methods](research/methods.md) · [Machine-readable results](results/001/summary.json)

## Run the experiment

Use Python 3.10 or newer. NumPy is the only runtime dependency. The experiment runs on a CPU and generates all data locally.

```bash
git clone https://github.com/logan-exe/autogenesis.git
cd autogenesis
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m autogenesis --out runs/pilot
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` in place of the `source` command.

Open `runs/pilot/report.md` to compare your scores with the [reference run](results/001/report.md). The default seed is 42. Choose a fresh output directory for each run to preserve earlier results.

| To reproduce | Run from the repository root |
| --- | --- |
| A small smoke test | `python -m autogenesis --quick --out runs/smoke` |
| The paired decision bound | `python -m scripts.pair_bound runs/pilot` |
| All eight refits | `python -m scripts.replicate` |
| The README graphics | `python -m scripts.figures` |
| The test suite | `python -m unittest discover -s tests -v` |

## Research notebook

Three lines of research meet at one decision point. The current prototype makes a single choice per episode. Each row separates the working implementation from the longer-term question.

| Research direction | Working today | Open question |
| --- | --- | --- |
| [Episteme · Diagnosis](research/diagnosis.md) | [Nearest-neighbor policies](autogenesis/controller.py) estimate task families and action costs. | Can the learner recognize when its own representation is inadequate? |
| [Morphogenesis · Growth](research/joint-adaptation.md) | [A two-unit network](autogenesis/network.py) can grow to six units or add predefined features. | Which structural changes preserve knowledge across a lifetime of tasks? |
| [Darwin · Learning rules](research/rule-discovery.md) | [Offline search](autogenesis/experiment.py) ranks 18 predefined update settings. | Can the system synthesize a transferable learning rule within a fixed budget? |

Prior work already combines structural and synaptic adaptation. Our focus is the **decision to intervene**. The results here cover small synthetic problems, hand-designed diagnostics and a finite menu of actions. Autonomous concept invention and optimizer synthesis remain research goals.

**Next up** &nbsp; [Experiment 002 · When should the controller abstain?](ROADMAP.md)
