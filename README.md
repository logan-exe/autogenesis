# Autogenesis

**Can a neural network tell which part of its learning process needs to change?**

A stalled learner could need more capacity, a different update rule or information that its inputs do not contain. Autogenesis studies how to choose between those interventions with a limited budget.

## Research notebook

| Question | Evidence and experimental design |
| --- | --- |
| Can a learner recognize its own limitations? | [Episteme · Diagnosis and identifiability](research/diagnosis.md) |
| When should a network change shape? | [Morphogenesis · Joint adaptation](research/joint-adaptation.md) |
| Can we discover a better update rule? | [Darwin · Optimizer search and transfer](research/rule-discovery.md) |

[Experiment 001](research/protocol.md) tests whether a diagnosis helps a controller choose a repair more effectively than predicting each repair's payoff directly.
