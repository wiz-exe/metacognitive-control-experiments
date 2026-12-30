# Plan for Experiment 3 and follow-up analyses

Written 2026-12-30 06:54 UTC, after Experiment 2 and after a critique of the paper, before any network of Experiment 3 was trained
and before any of the follow-up analyses below was run. This is a local plan, not a public preregistration.
No crossed cell was piloted. What was already known: in Experiment 2, lock-in counts hardly change with the
threshold (75% to 99%), and the results for composites hold in disjoint pairs of networks.

## Experiment 3: what causes lock-in?
In Experiment 2, self-selected and random checks differed in two ways. The predictor learned from different checks,
and the selector was updated by a different rule (score function or direct weighting). Experiment 3 crosses the two.
Encoders are trained on prediction alone. In every batch the check from which the predictor learns and the check from
which the selector learns are drawn independently. New seeds. 24 networks per architecture (MLP, CNN, GRU) and cell,
288 in all. All other settings as in Experiment 2. No network is excluded.

| Cell | Predictor learns from | Selector learns from (update rule) |
|---|---|---|
| self_self | the network's own checks | its own checks (score function) |
| self_random | the network's own checks | random checks (direct weighting) |
| random_self | random checks | its own checks (score function) |
| random_random | random checks | random checks (direct weighting) |

Outcome: number of networks whose mean choice probability exceeds 95% for one channel (72 per cell, exact intervals),
also at 80%, 90% and 99%.
Predictions: (1) lock-in in self_self and self_random; (2) no lock-in, or almost none, in random_self and random_random;
(3) in locked-in networks a successful check of the neglected channel is worth less than one of the preferred channel.
Lock-in in random_self as often as in self_self would speak against the account in the paper and for the update rule.

## Follow-up analyses of the 72 reference networks of Experiment 2 (no new training of these networks)
4. Covariation. Measure (a), as published: strata of the error counts in A and B and the offer. Measure (b): (a) after
   removing linear effects of the position of every error in A, B and C. Measure (c): 1,024 error histories, each shown
   with 48 random assignments of signs to reads, so that the whole history of errors is fixed and only features that
   carry no evidence vary. Predictions: composites come closer to zero from (a) to (c); in (c) the interval for
   composites includes zero; single networks stay above composites in every architecture.
5. Nonlinear information. A classifier with two hidden layers is trained to tell the high from the low error rate of A
   from the code before and after removal of the mean difference, and after a stronger removal that subtracts the mean
   code for each number of errors in A. Outcome: share of the ideal observer's information, Var(q), that it recovers.
   Predictions: a linear classifier recovers nothing after the first removal; a nonlinear one recovers some; it recovers
   little after the second; forecasts, choices and costs after the second removal are like those after the first.
6. Cost of removal, split into the information that the network had used, the loss beyond a constant forecast for A
   (a sign of codes outside the trained range), and changes for B and C. Calibration of the intact forecasts and the
   lower bound on the cost without the assumption of calibration. No predictions.

Added 2026-12-30 06:59 UTC, still before any of the analyses 4 to 9 was run:

7. An intervention aimed at one output. For every episode the code is moved by the smallest displacement that sets the
   forecast for A to its average (Newton steps along the gradient of the forecast). Outcome: share of the choice contrast
   for A that is lost. Prediction: a substantial share in single networks. In composites the share is zero by
   construction, because the displacement stays in the half that the predictor reads.
8. The two networks of Experiment 2 with a joint encoder and random checks that learned almost nothing about A are
   trained for another 2,200 batches. Prediction: they recover.
9. Eight networks per architecture are trained at 0.15 and 0.25 with ten times as many batches (22,000). Prediction: the
   forecast contrast comes closer to the 1.6 points of the ideal observer.

Added 2026-12-30 07:01 UTC, after a trial run of the code on one network (MLP 0) and before any other network was
analysed. In that network a nonlinear classifier still recovered 97% of the information after the first removal and
96% after the second. Neither removal therefore erases the information, and both only make it unreadable for the trained outputs.

10. Complete removal. The code of every episode is replaced by the mean of 16 codes in which the history of A is replaced
    by histories of A drawn at random from the task, with the histories of B and C left as they were. The result does not
    depend on the true history of A, so nothing about it can be left. Outcomes as for the other removals. Prediction:
    forecasts, choices, costs and accuracy as after the first removal.
