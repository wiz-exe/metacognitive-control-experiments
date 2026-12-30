# Plan for Experiment 2

Written 2026-12-30 05:57 UTC, before any network analysed in Experiment 2 was trained.
This is a local plan, not a public preregistration. It follows a pilot with other seeds (80 MLPs, 16 per
condition) whose results were known when the plan was written. Pilot networks are not analysed in Experiment 2.

## Networks
MLP, CNN and GRU, 24 networks per architecture and condition, 504 in all. A network index fixes the initial
weights, the training episodes and the test episodes in every condition of its architecture. No network is excluded.

| Condition | Who selects the check in training | Selector gradient reaches the encoder | Error risks |
|---|---|---|---|
| self_joint | network | yes | 0.035, 0.36 |
| random_joint | chance | yes | 0.035, 0.36 |
| self_predonly | network | no | 0.035, 0.36 |
| random_predonly (reference) | chance | no | 0.035, 0.36 |
| random_predonly_07_33 | chance | no | 0.07, 0.33 |
| random_predonly_10_30 | chance | no | 0.10, 0.30 |
| random_predonly_15_25 | chance | no | 0.15, 0.25 |

## Questions, outcomes and predictions
1. Does lock-in depend on who selects the check? Outcome: number of networks whose mean choice probability exceeds
   95% for one source. Prediction: lock-in occurs only when networks select their own checks.
2. Does an encoder trained on prediction alone support reliability-based choice? Outcome: choice contrast in the
   reference condition. Criterion: lower 95% limit above zero in each architecture. Benchmark: ideal observer, 46.2 points.
3. Can removal of the mean difference tell a shared code from separate codes? Outcome: forecast and choice contrasts
   after removal, in single networks and in composites whose predictor and selector come from different networks
   (network i with network i+1, last with first). Prediction: both contrasts near zero in both cases.
4. Can covariation at fixed error counts tell them apart? Outcome: correlation between the forecast (log odds that the
   stored answer in A is wrong) and the selector logit, within strata of the A count, the B count and the offer, after
   removing linear effects of the C count and of the current reads. Prediction: higher in single networks.
   Criterion: 95% interval of the paired difference above zero in each architecture.
5. Does the cost of removal follow the ideal observer, and does accuracy register it? Outcome: change in mean Brier loss
   and in accuracy before checking, at each pair of risks. Predictions: Brier cost close to Var(q)/3; interval inside
   +/-0.005 at 0.10/0.30 and 0.15/0.25 although the information is lost; no change in accuracy at any pair.
6. Networks trained at 0.035/0.36 and tested at narrower risks. Prediction: cost near zero, because their forecasts
   are miscalibrated there.

## Statistics
Networks are the sampling units. Means with two-sided 95% Student t intervals (23 degrees of freedom), exact
Clopper-Pearson intervals for proportions. No tests beyond the criteria above.
