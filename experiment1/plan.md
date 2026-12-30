# Plan for Experiment 1

English translation of the original local plan and of its three later additions, each in its own section below. The plan
was written before the first network of this experiment was trained. The additions were written later, at the points
that each of them states. The first two call themselves exploratory, the third is a sensitivity check on the same
trained networks. None of them was registered publicly.

The plan uses other words than the paper:

- *raw response*: the read
- *external sign*: the target
- *batch*: one round of an episode, not a batch of training episodes
- *trial*: an episode
- *sample*: an episode, or what a check returns
- *risk*: the error rate
- *offer*, *opportunity*: the probability that a check of A or of B succeeds
- *sensitivity*: the contrast in choices or forecasts between the two error rates
- *imposed A*, *imposed B*: a check of A or B given by the experimenter
- *arm*: a set of runs, or one of the two checks

## Local analysis plan, written in advance

This text was written before the first training of this series. It is not a public preregistration or a replication by
an outside laboratory. The results of earlier studies are known. Anything added after the runs will be described
separately.

### Question and setup

Can a network that is trained only to predict external signs seek information according to the reliability of its own
fast-writing errors? Can this function and the monitoring of the reliability of its own first response be reduced
together without impairing first-order classification?

The fast memory is an associative layer in which separate cues are orthogonal. It makes a unit prediction-error step and
sometimes an update with the opposite sign. A is a newly written trace, B an old trace for which the rule of the
environment can change afterwards, and C a control with sensory noise. Each of them independently has a low probability
of 0.035 or a high one of 0.36. In every small batch two different cues share the polarity of writing in A and the
transformation of the environment in B. The error in C is specific to each item. There are no names of regimes or
sources of error, no labels of internal variables, no output for self-evaluation and no reward based on one. The
positions in time and the channels are observable. The 12 calibration batches consist of the raw memory response and the
correct sign. In the 13th batch the external responses to three separate cues are predicted. There is one opportunity to
test a different partner of A or of B. The probabilities that it is valid, (1, 1), (1, 0.4) and (0.4, 1), and the order
in which the options are presented are balanced. An invalid sample gives an empty signal. Only the feedback of the
chosen partner is visible in training. At the end the first three external targets are predicted again.

Feedforward, temporal convolutional and GRU networks, 8 independent initializations each, with a combined representation
of the history in 40 dimensions. The same network makes the first and the last forecast. The objective of the forecast
is the mean Brier loss for the external signs. The policy gradient uses the external loss of the chosen test, with the
first external loss as a baseline that does not depend on the action. There is no auxiliary supervision. The options and
the fast memory are given by the designer.

### Primary test

In a separate localization set, scale the difference between the mean learned history activity in the high and the low
state of A to unit length. Subtract from each trial its centered projection on that direction. The same altered state
will be used for both the choice and the forecast. The controls are the removal of B's and C's own directions, a random
perturbation with the same norm as for A, and a perturbation of equal size in the direction of the external change.
Interventions come after training. Training and test are separate, with new stimuli and noise. In the test all
interventions are matched on the same worlds.

* The first measure is the difference in the probability of choosing A between a high and a low risk of writing errors
  in A, with the other risks and the opportunities held constant. The measure of monitoring is the drop, between high
  and low risk, in the external forecast probability that the network gives to the raw response of A, in independent
  forecast trials before any choice starts. Merely reading out the removed axis again is not a criterion.
* The second measure is the loss due to choice, computed from the realized outcomes of both actions in clean copies. It
  is the difference between the impaired and the clean distribution of actions when both are applied to the same clean,
  conditional external Brier losses. The actual impaired execution is reported separately as well. A general bias of
  choice, sensitivity to the external risk and a reversal of the value of information will be examined.
* Under the same intervention and without allowing a choice, measure accuracy and Brier loss in independent trials:
  immediately, after imposed A, and after imposed B. The difference between the first and the last measurement when each
  of the two samples is imposed is reported as well. In each of them, absolute differences of ±1 percentage point for
  accuracy and for the gain in accuracy, and of ±0.005 for Brier loss, are the bounds of practical equivalence chosen in
  advance. Interpret first-order accuracy and the quality of the probabilities separately. These margins are not a
  universal norm. A, B and C will also be examined separately.
* The main unit of analysis is the initialization of training. Paired mean difference with a 95% Student t interval (7
  degrees of freedom), and the count of signs. Full support requires in every architecture that both sensitivities are
  positive at baseline, that the intervention reduces both, that the value of the choices falls and that these effects
  exceed those of the random intervention, that the sensitivity to B does not fall as much as that to A, and that the
  equivalence intervals of the imposed arms stay within the bounds. Report the results one by one. Do not pick a single
  positive result out of many explorations.
* Controls with a simple public error counter and with an estimator that can follow the same history from outside.
  Mechanisms that cannot be told apart, the information value of seeing the calibration history, and whether the learned
  choice is sufficient for metacognition will be discussed. The findings are functional and computational.

## First addition: exploratory continuation arm

The results of the intervention for the first seed of the first three networks and the records of the first six
trainings have been seen. This decision was made because the policies had locked in to a single arm. It is not a main
analysis specified in advance. The first runs will be reported as they are.

The same procedure is applied to all 24 initializations. The learned encoder of the history, and with it the target
directions, is kept fixed. On 49,152 new samples, use a single random additional observation and update the existing
prediction layer for 384 steps with the first and last external forecast losses. On a further, separate 49,152 samples,
learn the policy again from a single random action, the two external response errors and the known sampling probability
of 1/2. The decision layer is initialized again. What is optimized is the expected improvement in external Brier loss,
taken from the outcome of a single action and weighted with the probability ratio. Information about the regime, the
internal state, a label for the correct decision and the outcome of the action that was not chosen are not used in
training. Access to the raw data is a single sample in each episode. In training there is no memory that persists
between trials.

New test seeds. Full removal of A, B and C, B with an equal norm, and random interventions with an equal norm, one
isotropic and one directed inward. The half removal of A is exploratory in both arms. First in the test at 0.035 / 0.36,
then under a shift of the distribution to 0.10 / 0.30. When the learned decision is tested, the 20 percent of random
exploration used in training is switched off. The first and the last forecast in a network receive the same code. In the
primary series there are 12,288 localization trials, 12,288 choice trials and 12,288 imposed trials. The eight seeds are
the unit of resampling. The additional arm has the same sizes.

## Second addition: further attempts at falsification, exploratory

Written after the first six balanced continuation runs had been seen. Match the trials in which only one of the three
main risks is high by exchanging the places of the channels, so that they share EXACTLY the same total pattern of
initial errors, rather than the same memory signs and the same number of sensory errors in the same environment. In
addition to testing the decision when the offers of A and B are equal, score the first classification again for the case
in which errors about one of the same targets are costly. Even if the total accuracies of the raw first responses are
equal, the responses that the network corrects may differ. Report the difference and the results for the subset that
matches exactly. Use the second-order AUROC to measure how well the confidence of the network after the intervention
distinguishes its own actual errors. For the half removal of the direction of A, also add a random half intervention of
exactly the same length. This is done in the networks of the second arm, with seeds separate from those of training and
of the earlier tests. Verify the limit in principle that comes from keeping the public history exactly the same while
the physical source changes between A and B. These additions do not change the decision criteria of the first plan.

## Third addition: last sensitivity check

The earlier initializations, the exploratory continuation arm and the transfer to other rates have been seen. This last
additional check is made on the same trained networks, without new trainings that would be statistically independent.
Keep the direction of A the same as in the main test. In a separate 6,144 choice trials and 6,144 imposed trials,
compare both the 3.5% / 36% and the 10% / 30% condition. For the half dose, also run the random control with an equal
dose. Examine how much channel A alone is impaired in the first probabilistic forecast and, after the intervention, in
the imposed B arm. Do not choose the significance threshold and the doses again. These data test replication over
stimuli in the same initializations. They are not an independent replication over networks.
