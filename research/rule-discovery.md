# Darwin · When is it worth inventing an update rule?

Suppose a network stops improving. Trying a different learning rate takes one trial. Searching for an equation might take hundreds. **Can a diagnostic signal predict when spending that budget on synthesis will beat spending it on ordinary training or additional capacity?** The proposed experiment below specifies a budget for a future test.

## What counts as discovery?

Choosing Adam over SGD is **selection**. Fitting a step size is **tuning**. Constructing an expression whose sequence of operations was unspecified is **synthesis**. A synthesized expression can still be equivalent to a known rule. Report rediscoveries separately. If the expression consumes a backpropagated gradient, describe the result as an optimizer, even if each parameter is updated independently.

## Closest precedents

**Choosing and learning optimizers.** Andrychowicz et al. trained recurrent networks to produce updates and tested transfer to problems with similar structure. A more recent controller learns both which existing optimizer to run and how long to run it. Its advantage depends on the available budget and the portfolio. This makes a strong selection policy an essential control. [Learning to learn by gradient descent by gradient descent](https://arxiv.org/abs/1606.04474) · [Reinforcement learning to choose optimizers](https://arxiv.org/abs/2609.01811)

**Program search.** AutoML-Zero evolved entire training programs from elementary operations, including a rediscovery of backpropagation. Chen et al. discovered Lion by searching optimizer programs. Their Figure 3 shows why ranking by performance on a cheap proxy is risky. Search can keep improving the proxy as performance on larger validation tasks degrades. [AutoML-Zero](https://proceedings.mlr.press/v119/real20a.html) · [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675)

**The closest overlap.** Brum and Finkelstein searched fixed-depth expressions over gradient and moment features for small regression problems. OPTScientist searches typed optimizer programs and even proposes language extensions in response to recurring failures. Its authors identify transformer pretraining as their main evidence base. These precedents rule out a broad claim of priority for failure-guided optimizer search. A narrower question concerns the allocation of compute between structural changes and update synthesis at the same checkpoint. [Fixed-depth symbolic regression](https://arxiv.org/abs/2607.21855) · [OPTScientist](https://arxiv.org/abs/2607.20486)

**Transfer and cost.** VeLO reports roughly 4,000 TPU-months of meta-training. Celo reports 24 GPU-hours with a different recipe and evaluation suite. These figures do not establish a hardware-normalized speedup. The μLO study shows that parameterization affects transfer to wider networks. An apparent optimizer failure immediately after growth could therefore reflect scaling. [VeLO](https://arxiv.org/abs/2211.09760) · [Celo](https://arxiv.org/abs/2501.12670) · [μLO](https://arxiv.org/abs/2406.00153)

**Local credit assignment.** Perin et al. construct sparse polynomial losses from layer-local quantities on small networks. Testing that stronger form of discovery would require removing the global gradient from the candidate inputs and auditing each layer's available signals. [A method to automatically discover symbolic local learning rules](https://arxiv.org/abs/2611.12248)

## A bounded experiment

1. **Freeze the search language.** Let `g` be the current gradient and `m` its exponential moving average with decay 0.9. Search expressions `E(g, m)` with at most seven nodes using addition, subtraction, multiplication, sign and tanh. Apply `w ← w − η E(g, m)` elementwise. Draw η from a fixed grid shared with the controls. Save every expression, step size, seed and outcome. Count divergent trials against the budget.

2. **Allocate compute explicitly.** Start each arm from the same checkpoint. Allow 16 trials of 32 minibatches each, then replay the selected candidate from the checkpoint for 256 minibatches. That gives 768 baseline updates per arm. Convert this allowance to a cap on estimated arithmetic operations, including validation and candidate evaluation. Wider models may take fewer steps. Log elapsed time, peak memory and controller training costs separately. Publish both first-use and amortized costs.

3. **Make the comparison hard.** Include uninterrupted training, tuned SGD with momentum, tuned Adam, width growth, random expression search and mutation-based search. Match data order and initialization. Let each tuned method spend its allowance on validation. Compare a learned controller with a fixed strategy chosen on development tasks and with the same controller trained on shuffled diagnostics. During evaluation, charge the controller for every branch it actually tries.

4. **Separate search from transfer.** Develop on linear and polynomial regression. Freeze the grammar, controller and winning expressions before evaluating on unseen sinusoidal targets and wider networks. Test twice, first with the frozen expressions and then with fresh search. The second run measures transfer of the search procedure. Keep final test labels out of every selection decision.

5. **Try to disprove novelty.** Simplify expressions algebraically and compare update traces against known rules on random, zero, tiny and alternating gradients. Check equality up to learning-rate rescaling. Matching traces suggest duplication. Different traces alone cannot establish a new algorithm.

Use paired differences in final test error relative to the best development-selected conventional strategy. Report per-family results, failure rates and a paired bootstrap interval over independent task instances, averaging seeds within each instance. If shuffled diagnostics work equally well, the evidence for diagnosis is weak even if synthesis wins.

## Search scope

Targeted web and arXiv searches included `symbolic discovery optimization algorithms Lion program search generalization`, `learning rule discovery local plasticity Hebbian meta-learning cross architecture transfer`, and `dynamic optimizer selection learning rule discovery optimizer switching reinforcement learning`. This is a focused comparison of primary reports, including preprints. It cannot establish exhaustive coverage or independent replication.
