# What has already been built?

**Joint adaptation has direct precedents.** Networks can already develop connections and change synaptic strengths during the same lifetime. A more specific question for Autogenesis is whether estimating *why* learning stalled helps choose the next intervention on an unfamiliar task. How much does an explicit diagnosis buy over predicting the payoff of each intervention directly?

## The closest comparison

Plantec and colleagues' **Lifelong Neural Developmental Program** (LNDP) is a particularly close match. The authors evolve parameters of a graph-based update mechanism with CMA-ES. During a control task, the mechanism uses activity, reward and internal state to change connection strengths and to add or remove edges. An initially empty graph can acquire functional connections through experience. The paper reports benefits from structural plasticity in CartPole and in foraging with changing rewards. In foraging, the average fitness improved even though maximum fitness was similar across conditions. [Plantec et al., 2024, methods and results](https://arxiv.org/html/2406.09787v1) · [Authors' implementation](https://github.com/erwanplantec/LNDP)

Two observations matter for experimental design. First, a change in foraging behavior could follow either a weight change or a connectivity change. Successful behavior alone cannot tell us which repair was necessary. Second, the structurally plastic model had 1,854 parameters to optimize, compared with 1,468 in the ablation. Removing a mechanism can also remove capacity. A convincing comparison should report both an ablation and an alternative use of the same resources. [LNDP, results and discussion](https://arxiv.org/html/2406.09787v1)

## Which part changes, and when?

The terms *learning rule* and *self-modification* cover several distinct mechanisms. The following distinctions determine what a successful experiment would demonstrate.

| Prior work | Mechanism demonstrated | Consequence for Autogenesis |
| --- | --- | --- |
| [Schmidhuber, Zhao & Schraudolph, 1997](https://sferics.idsia.ch/pub/juergen/ssabook.pdf) | The success-story algorithm backtracks over policy modifications based on observed lifetime reward rates. The policy can include components of the learning algorithm. | Keeping or reversing a change has a long history. Specify the evaluation horizon and what information a rollback uses. |
| [Risi & Stanley, 2012](https://stars.library.ucf.edu/scopus2010/4439/) | Adaptive evolvable-substrate HyperNEAT evolves the geometry, density and plasticity of neuromodulated networks for maze learning. | Treat joint evolutionary design of wiring and plasticity as established. Specify which choices the learner makes during an episode. |
| [Real et al., ICML 2020](https://proceedings.mlr.press/v119/real20a.html) | AutoML-Zero evolves entire algorithms from mathematical operations, including two-layer networks trained by backpropagation. | State which primitives the search receives. Count selecting a predefined optimizer separately from discovering an update expression. |
| [Irie et al., ICML 2022](https://proceedings.mlr.press/v162/irie22b.html) | A self-referential weight matrix learns to modify itself at runtime through outer products and a delta rule. | Include a fixed-shape learner with adaptive weights to test whether changing the graph adds value. |
| [Lin & Chen, IJCAI 2026](https://ijcai.org/proceedings/2026/703) | NeuroEvolutionary Online Learning separates between-generation topology changes from within-rollout reward-modulated updates. | Compare a schedule that separates the two processes with a policy that chooses when to intervene. |
| [Kazanskii, 2026, preprint](https://arxiv.org/abs/2610.35108) | FlowGenesis uses changes in mean activations to guide splitting and pruning during training. It reports cases where width increases without comparable gains in effective dimensionality. | Test simple triggers and measure the resulting representations before attributing concept formation to growth. |

A further warning comes from **Medvid, Valenia and Glybovets**. They examined 50,000 developmentally grown controllers and separately co-evolved plasticity parameters with the developmental genome. CartPole favored anti-Hebbian updates in many runs, while Acrobot yielded rates near zero. A random recurrent network control reproduced some of the patterns. These findings motivate an option to leave the network alone and a control with ordinary random wiring. The two control tasks offer limited evidence about other domains. [Activity-Dependent Plasticity in Morphogenetically-Grown Recurrent Networks, 2026, preprint](https://arxiv.org/html/2604.03386v2)

## A test that could disprove the case for diagnosis

The following experiment is a proposal for a later comparison.

1. **Save a decision point.** Keep the learner, optimizer state, remaining budget and random streams. Fork each checkpoint for continued training, a structural change, a learning-rule change and both changes together. Record performance on identical examples. Give the policies access only to information available before the fork.
2. **Estimate the interaction.** For a higher-is-better score, compute `both − structure − rule + continue` per checkpoint. A positive difference means the combined improvement exceeds the sum of the separate improvements on that scale. Report uncertainty across independent task draws. Multiple forks of a single state are paired measurements.
3. **Isolate diagnosis.** Compare a model that predicts a failure category and chooses a repair from that prediction with a model that predicts repair outcomes directly. Match observations, candidate actions, capacity and training budget. Include a shuffled-label control to check whether extra supervision alone helps. Report the cost of generating labels and evaluating discarded candidates.
4. **Break shortcuts.** Hold out entire task families and test combinations of failures. Include pairs with identical observable histories but different hidden causes. In those pairs, ask whether a paid diagnostic probe improves decisions enough to justify its cost. Without additional observations, identical histories must yield the same decision distribution.

If diagnosis improves label accuracy while the direct policy achieves equal or better held-out utility, the practical case for a diagnostic stage remains unproven. An interaction between architecture and rule changes could still be a useful finding in its own right.

## Search scope

This targeted review used web and arXiv full-text searches for evolving plastic networks, neural developmental programs, joint topology and learning-rule search, and self-modifying policies. Selection favored work with concrete mechanisms for structural adaptation, learning-rule change or reversal. Evidence ranges from publication abstracts to full methods and results for the closest comparisons. This is a focused prior-art assessment, with no independent replications or claim of exhaustive coverage.
