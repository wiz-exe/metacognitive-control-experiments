# Experiment 2

504 networks, 24 of each architecture (MLP, CNN, GRU) in each of seven conditions. The names of the conditions say who
picked the check during training (`self` or `random`) and what trained the encoder (`joint`: the gradients of both
outputs, `predonly`: prediction alone). A suffix gives the error rates if they were not 0.035 and 0.36. The 72 networks
of `random_predonly` are called the reference networks.

Within an architecture, network *i* starts from the same weights in every condition, and its training and test episodes
are drawn with the same random numbers. At other error rates these numbers give the same reads with other errors.

| File | Content |
|---|---|
| `plan.md` | Local plan, written before any of these networks was trained. It says *stored answer* for the read, *risk* for the error rate, *source* for the channel and *offer* for the two probabilities that a check succeeds |
| `experiment2.py` | Task, networks, training and evaluation (JAX) |
| `params/` | Trained parameters, one file per network (`<condition>__<arch>__<network>.npz`) |
| `per_network.csv` | One row per network and test: contrasts, losses, accuracy, covariation |
| `summarize.py`, `summary.json` | Means, intervals and counts |
| `observer.py`, `observer.json` | Exact values for the ideal observer, without simulation |

`per_network.csv` has 792 rows: 504 for the networks at the error rates of their training (`kind = single`), 72 for
composites with the encoder and predictor of reference network *i* and the encoder and selector of network *i* + 1, or 0
after 23 (`composite`), and 216 for the reference networks tested at narrower error rates (`transfer`). `test_risks`
gives the error rates of the test.

The array `curve` in the files of `params/` is the training curve. Its three columns are the probability of checking A
(with the floor of 0.1 used in training) and the loss before and after the check, each averaged over 20 batches.

## Where each result comes from

`experiment2.py evaluate` writes `per_network.csv`, and `summarize.py` computes `summary.json` from it. Figures 3 to 5
are drawn by `../figures/make_figures.py`.

| In the paper | Rows and columns of `per_network.csv` | Key in `summary.json` |
|---|---|---|
| Lock-in and choice contrasts (Fig. 3a), value of a successful check to locked-in networks | four conditions at 0.035/0.36, `kind = single` | `self_joint`, `self_predonly`, `random_joint`, `random_predonly` |
| Value of a successful check of A and of B after random checks | `condition = random_predonly`, `kind = single`: `validA` minus `validB` | `reference_gain_A_minus_B` |
| Two networks with weak forecasts for A (3.5 and 0.1 points) | `condition = random_joint`, MLP 10 and CNN 16: `forecast`, `choiceB` | none |
| Removal in single networks and composites (Fig. 4a,b; Table 1) | `condition = random_predonly`, `kind = single` or `composite`. In Table 1: `dBrier0_A` (initial forecast), `choice_cost_A` (choice alone), `dUnequal_A` (decision about A) | `single`, `composite` |
| Planned measure of covariation | same rows, `covariation`. It is larger in network *i* than in composite *i* in 71 of 72 cases | `single`, `composite`, `covariation_difference` |
| Two-error rule against the selectors | same rows, `kind = single`: `behind_threshold` | `single` |
| Networks trained and tested at other error rates (Fig. 5; Table 1) | conditions with a suffix: `dBrier0_A`, `dAcc0_A` | `pairs` |
| Networks trained at 0.035/0.36 and tested at other error rates (Fig. 5a; Table 1) | `kind = transfer`: `dBrier0_A`, `dAcc0_A` | `pairs`, under `transfer` |

The values for the ideal observer are in `observer.json`. Only the curve in Fig. 5a is computed in `make_figures.py`,
with the same formula.

Other results on these networks come from `../experiment3/`. `summarize.py` there gives lock-in at other thresholds, the
forecast contrasts of locked-in and other networks, the composites that share no network and the Bonferroni correction.
`followup.py` gives the follow-up rows of Table 1, what classifiers recover, the covariation in Fig. 4c, the last rows
of Fig. 4a,b and the longer training.

## Columns of `per_network.csv`

| Column | Meaning |
|---|---|
| `mean_pi` | mean probability of checking A. A network counts as locked in above 0.95 or below 0.05 |
| `forecast` | forecast contrast for A: fall in the probability assigned to the read of A when its error rate is high, in percentage points |
| `choiceA`, `choiceB` | choice contrasts: rise in the probability of checking A when the error rate of A is high, and of checking B when that of B is high, in percentage points |
| `brier0`, `acc0` | Brier loss (not multiplied by 1,000) and accuracy (percent) of the initial forecast |
| `validA`, `validB` | fall in Brier loss after a successful check of A or B |
| `dBrier0`, `dBrierA`, `dBrierB` | change in Brier loss before a check and with A or B checked |
| `dBrier0_targetA` | change in the Brier loss of the initial forecast for A alone |
| `dAcc0`, `dAccA`, `dAccB` | the same changes in accuracy, in percentage points |
| `dUnequal` | change in decision loss for A with unequal error costs |
| `choice_cost`, `total_cost` | cost of the altered choices alone, and together with the altered forecasts |
| `gain_random`, `gain_offer` | advantage of the trained choices over random ones, and over always taking the check that is more likely to succeed |
| `behind_threshold` | loss of the trained choices minus that of the two-error rule. This rule treats a channel as unreliable after two or more errors and takes the check with the larger expected gain |
| `covariation` | correlation of two log odds, that the read of A is wrong according to the forecast and that A is checked. The numbers of errors in A and B and the chances of success are held fixed. The effects of the number of errors in C and of the new reads are removed by regression |

A last letter names the intervention: `_A`, `_B` and `_C` the removal of that channel, `_R` a random displacement of the
same length as `_A`. `forecast_A`, for example, is the forecast contrast that is left after the removal of A. Losses are
multiplied by 1,000 except for `brier0`, and Brier losses are means over the three targets except for `dBrier0_targetA`.
`gain_random`, `gain_offer`, `behind_threshold` and `covariation` were computed at 0.035 and 0.36 only.

## Keys of `summary.json` and `observer.json`

In `summary.json` an interval is a list of the mean and the lower and upper 95% limit. Three intervals or three counts
in a row stand for MLP, CNN and GRU. The four conditions at 0.035/0.36 have further keys. Where no network is locked in,
these are only `exact95` and `min_choice`:

| Key | Meaning |
|---|---|
| `exact95` | exact interval for the share of locked-in networks, as a proportion |
| `min_choice` | lowest choice contrast of a network |
| `prefer_A`, `least_extreme` | number of locked-in networks that check A, and the lowest mean probability with which a locked-in network checks its preferred channel |
| `gain_preferred`, `gain_other`, `gain_difference` | value of a successful check of the preferred channel, of the other one, and the difference, in the locked-in networks of all architectures |
| `max_abs_choice_locked`, `min_choice_flexible` | largest absolute choice contrast of the locked-in networks, and lowest choice contrast of the others |

`observer.json` gives contrasts in percentage points and losses that are not multiplied by 1,000. Under `pairs`, for
each pair of error rates:

| Key | Meaning |
|---|---|
| `V` | rise in the mean Brier loss of the initial forecast when the history of A is withheld |
| `V_after_check_of_A` | the same rise when A is checked, a fifth of `V` |
| `bound` | upper limit of `V`, the squared difference between the error rates divided by 12 |
| `forecast_contrast`, `choice_contrast` | contrasts for A |
| `unequal_costs` | rise in the decision loss for A with unequal error costs when its history is withheld |
| `transfer_from_wide` | as `V`, for an observer that keeps assuming 0.035 and 0.36. Below zero its forecasts are better without the history |

The other values belong to 0.035 and 0.36 unless stated otherwise:

| Key | Meaning |
|---|---|
| `policies` | mean loss after a random check (`random`), the best one (`best`), that of the two-error rule (`threshold_rule`) and the one that is more likely to succeed (`availability_only`). `share_threshold` and `share_availability` are the parts of the improvement from `random` to `best` that the last two reach |
| `choice_only_cost`, `total_cost` | rise in the loss after the check when the choice alone lacks the history of A, and when the forecast lacks it too |
| `choice_contrasts_without_A_history` | choice contrasts for A and for B when the choice lacks the history of A |
| `auroc_A_count`, `auroc_B_count` | area under the ROC curve when answers to A are ranked by the number of past errors in A or in B, fewer errors first, and exactly one channel has the high error rate |
| `largest_contrast_within_margin` | largest forecast contrast whose removal can cost no more than 0.005 if the forecasts are calibrated, at any pair of error rates |
| `least_cost_of_abolishing_26.5_points` | lowest cost of removing a forecast contrast of 26.5 points if the forecasts are calibrated, at any pair of error rates |
| `gap_at_which_V_reaches_0.005` | difference between two error rates around 0.2 at which `V` is 0.005 |
| `V_by_history_length` | `V` for histories of 4 to 48 rounds |

## To run

Python 3.10, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3 and JAX 0.6.2, CPU only (`../requirements.txt`). In this folder

    python summarize.py
    python observer.py

take a few seconds. `summarize.py` works from `per_network.csv`, `observer.py` needs no input.

To train all networks again, first move `params/` away, because `train` skips networks whose file is there. Training
takes one to two hours in a single process, and `evaluate`, which writes `per_network.csv`, about five minutes:

    python experiment2.py train
    python experiment2.py evaluate

Both steps can be split over several processes, for example `train 0 4` to `train 3 4`. After a split evaluation,
`python experiment2.py merge` joins the parts into `per_network.csv` and deletes them.

New training does not repeat the stored weights exactly, even on the same computer. With encoders trained on prediction
alone the difference hardly shows. In 60 such networks that were trained again (networks 0 to 3 of each architecture in
these five conditions) no contrast changed by more than 0.05 points.

With joint encoders small differences can grow during training. All 144 networks of `self_joint` and `random_joint` were
trained again. In 38 of them a choice contrast changed by more than 1 point, in one by 45 points, but the means of the
architectures changed by at most 2.6 points. In `self_joint` 43 networks locked in instead of 44 (CNN 19 no longer did),
in `random_joint` again none.
