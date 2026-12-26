# Episteme · Can a learner tell what would help?

A flat loss curve can accompany a model that needs more capacity, an optimizer taking microscopic steps, or an input that conceals the answer. A controller could choose a good intervention without ever distinguishing those causes. **Action selection and causal diagnosis need separate tests.** This distinction sets the bar for the metacognitive component of Autogenesis.

## What prior systems already do

### Monitor training and intervene

In 2012, Babu and Suresh described a meta-cognitive controller around a radial basis function network. It uses signals including classification confidence and hinge error to choose how to process each example, including how to grow the network. Their work already links monitoring and structural change. [Meta-cognitive Neural Network](https://doi.org/10.1016/j.neucom.2011.12.001)

AutoTrainer watches for five training problems, including vanishing gradients and oscillating loss, then applies built-in repairs. DeepFD learns to map runtime features to suspected fault types and locates the associated program statements. Together, these establish two strong comparisons for Episteme. One is a hand-written diagnostic rule with a repair table. The other is a learned fault classifier with the same table. Neither comparison requires discovering new learning rules. [AutoTrainer, ICSE 2021](https://people.cs.rutgers.edu/~jz798/papers/icse21.pdf) · [DeepFD, Cao et al., 2022](https://arxiv.org/abs/2205.01938)

### Choose an action from incomplete observations

Dynamic algorithm configuration treats a running algorithm as a system whose settings can change with its state. DACBench supplies common interfaces for studying that problem. Nguyen and colleagues study a related choice across training runs. From partial learning curves and a remaining budget, their agents decide which algorithm to train next. A learning curve can guide resource allocation even when the agent never names a fault. [DACBench, IJCAI 2021](https://ijcai.org/proceedings/2021/230) · [Meta-Learning from Learning Curves for Budget-Limited Algorithm Selection, 2024](https://arxiv.org/abs/2410.07696)

Two particularly relevant comparisons come from work on individual interventions.

| Decision | Precedent | Implication for Autogenesis |
| --- | --- | --- |
| When should a layer grow? | [NORTH*, Maile et al., 2022](https://proceedings.mlr.press/v188/maile22a.html) uses orthogonality of activations or weights to guide layer growth. | Separate the trigger from the initialization. A better initializer can make a poor trigger look effective. |
| Should the optimizer change? | [DOIT, Chen et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d8476e7b66b03104b1e394fde9ca8b9e-Abstract-Conference.html) predicts optimizer performance from parameter states and uses those estimates to switch optimizers. | Compare a diagnostic controller with direct prediction of each action's outcome using identical observations. |

### Recognize an incomplete representation

Shang and colleagues learn residual vectors to fill gaps in a concept bottleneck, then match them to entries in a candidate concept bank. This gives a concrete alternative explanation for apparent concept invention. A model may have recovered an existing concept from a supplied vocabulary. For a stronger test, withhold a compositional factor from the vocabulary, train on some combinations of its values, and test on unseen combinations. Intervene on the recovered feature and check whether predictions change in the direction the generator specifies. [Incremental Residual Concept Bottleneck Models, 2024](https://arxiv.org/abs/2404.08978)

## A limit on diagnosis

Consider two generators that expose the same input X. In the first, the label is a fresh fair coin flip. In the second, the label equals a hidden fair bit Z sampled independently of X for each example. Both produce exactly the same distribution of observed pairs (X, Y). Any training trace computed solely from those pairs and independent randomness has the same distribution too. Even an ideal classifier cannot beat chance at identifying the generator under equal prior probabilities.

The difference becomes observable if an intervention reveals Z, with an independent decoy bit returned in the coin-flip condition. This is a useful negative control. Above-chance diagnosis **before** the reveal warrants an audit for leakage. A useful controller should also learn when the cost of a reveal exceeds its expected benefit.

## Proposed decisive comparison

1. **Fork one checkpoint.** Apply each candidate intervention to a copy, including continued training. Share future examples and pair random draws where possible. Measure validation improvement, compute and memory separately. Keep test labels inaccessible to the controller.
2. **Separate two targets.** Score identification of injected causes with balanced accuracy and a confusion matrix. Score action selection by the performance gap to the best feasible branch in hindsight. Report ties and include the best constant action chosen on development tasks. A hidden generator label need not identify the best repair.
3. **Test the value of diagnosis.** Compare direct action prediction, a cause classifier followed by a fixed repair table, and a controller trained with both targets. Match observations and tuning budgets. Shuffle cause labels as a control for the auxiliary training signal.
4. **Change the setting.** Hold out entire task generators and model families, then introduce combinations of faults. Report uncertainty across independent tasks. Split before generating sibling traces. A 2026 preprint reports a 0.190 balanced-accuracy gap between within-program and held-out-program evaluations on its injected-fault corpus. That figure motivates the split and does not predict this project's results. [Evaluation-Strategy Gap in Fault Diagnosis of Deep Learning Programs](https://arxiv.org/abs/2606.26492)

The hypothesis worth pursuing is that explicit diagnosis helps transfer decisions across interventions and unseen tasks. If direct outcome prediction performs equally well at equal cost, the evidence favors the simpler controller.

## Search scope

Targeted review, December 2026. Searches of scholarly web results, arXiv and conference proceedings covered meta-cognitive sequential learning, DNN fault diagnosis and repair, learning-curve algorithm selection, dynamic configuration, neuron growth, optimizer switching and missing concepts. Sources were selected for a directly comparable signal, decision or evaluation protocol. This is a focused review of primary papers and abstracts. It cannot establish priority or exclude unpublished work.
