# Autogenesis research roadmap

## 001 · Choose an intervention

**Complete** · [Protocol](research/protocol.md) · [Report](results/001-c/report.md) · [Replication data](results/001-c/replications.csv)

The preview helped on the sensor pairs. The advantage of explicit diagnosis remains unresolved. All three full adaptive policies struggled on the wave task, where the extra channel was irrelevant. The immediate opportunity is to measure when learned intervention choices stop being trustworthy.

## 002 · When should the controller abstain?

**Proposed** · Treat wave as development data from now on. The pilot already exposed its results.

The working hypothesis is that a controller should fall back to its best fixed action when the training history looks unfamiliar. Distance to neighbors and disagreement among their action recommendations are two candidate signals. One can fail when distances concentrate, the other when all neighbors make the same mistake.

Compare always acting, always taking the fixed action, random abstention at matched coverage and a learned threshold. Fit thresholds without inspecting the new test outcomes. Report the fraction of episodes on which the controller acts, cost on those episodes, total cost including fallback and the change on familiar tasks. Count sensor and preview fees throughout.

### Seven daily commits

| Day | Deliverable | Check before committing |
| ---: | --- | --- |
| 1 | Freeze the comparison, fallback action, thresholds to try and primary metric in a new protocol. | Specify how a negative result will be interpreted. |
| 2 | Add two new task generators, such as a radial shell and a clipped projection. | Test split isolation and hold back the final draws. |
| 3 | Expose neighborhood distance and cost dispersion from the controller. | Verify that changing test outcomes cannot change either signal. |
| 4 | Implement fixed fallback and random abstention. | Check both extremes of the coverage scale. |
| 5 | Calibrate on development episodes. | Save the thresholds before unlocking test evaluation. |
| 6 | Run the frozen comparison across independent fits. | Keep repeated draws paired across policies. |
| 7 | Publish the cost versus coverage curve and an error analysis. | Include a case where abstention failed and link the raw decisions. |

## Further studies

| Direction | Test | Evidence that would change the plan |
| --- | --- | --- |
| Structural plasticity | Compare growth, a changed update and both together. Estimate their interaction with matched compute and memory reporting. | If fixed-width networks match growth under fair tuning, investigate initialization and scaling first. |
| Diagnostic probes | Vary channel reliability, price and number of preview observations. Learn when to request a preview. | If a fixed preview schedule performs as well, keep the simpler schedule. |
| Learning-rule synthesis | Move from predefined settings to a typed expression language and compare against tuned conventional optimizers. | If expressions collapse to known updates or fail on held-out widths, report rediscovery or lack of transfer. |
| Continual learning | Permit multiple interventions per task sequence, with explicit memory and rollback costs. | If gains come from extra replay or memory, isolate that contribution before making claims about self-modification. |

## Daily research practice

Keep each commit tied to a question, an implementation or a result. Put generated experiments under `runs/` while iterating. For a published run, archive its protocol, seed, setup, baselines, results and failures in a fresh numbered directory. Preserve the original report when revising an analysis.
