# Experiment 3 and follow-up analyses of Experiment 2

Experiment 3 asks why networks lock in, that is, end up checking one channel with a mean probability above 0.95. In
Experiment 2, letting a network pick its own checks changed two things at once, the feedback that the predictor saw and
the update rule of the selector. The 288 networks here, 24 of each architecture in each of four cells, separate them.
The first word in the name of a cell stands for the checks that the predictor saw, the second for the checks and the
update rule of the selector. In `self_random`, for example, the predictor learned from checks that the network had
picked and the selector from random ones.

In `random_self` and `random_random` network *i* has the same encoder and the same predictor. The columns `forecast`,
`brier0`, `validA` and `validB` of `lock_in.csv` are therefore equal in these two cells. Only the choices differ.

The folder also holds further analyses of the 72 reference networks of Experiment 2 (condition `random_predonly`). Its
scripts use the code, the trained networks and the results in `../experiment2/`.

| File | Content |
|---|---|
| `plan.md` | Local plan, with the times of its additions |
| `experiment3.py` | Training and evaluation of the 288 networks (JAX) |
| `params/` | Trained parameters, one file per network (`<cell>__<arch>__<network>.npz`), with the training curve as in `../experiment2/params/` |
| `lock_in.csv` | One row per network of Experiment 3 |
| `followup.py` | Follow-up analyses of the reference networks, and longer training |
| `followup_0.csv` ... `followup_3.csv` | One row per reference network (24 per architecture) |
| `extra_0.csv` ... `extra_3.csv` | Longer training: two networks of Experiment 2 that had hardly learned to use the reliability of A (`random_joint`, MLP 10 and CNN 16), and 24 new networks trained ten times as long at 0.15 and 0.25 |
| `average_0.csv` ... `average_3.csv` | Complete removal with 16 and with 256 random histories in 12 networks (not planned) |
| `summarize.py`, `summary.json` | Means, intervals and counts |

The numbers at the end of the file names are those of the four processes that shared the work.

## Where each result comes from

`experiment3.py evaluate` writes `lock_in.csv`. The three commands of `followup.py` write the tables named after them:
`networks` writes `followup_*.csv`, `extra` writes `extra_*.csv` and `average` writes `average_*.csv`. `summarize.py`
computes `summary.json` from these tables and from `../experiment2/per_network.csv`. Figures 3 and 4 are drawn by
`../figures/make_figures.py`.

| In the paper | Table | Key in `summary.json` |
|---|---|---|
| Lock-in in Experiment 3 (Fig. 3b), value of a successful check | `lock_in.csv` | `experiment3`. `locked_in_both`: number of networks that lock in with both kinds of checks for the selector, and of those among them that prefer the same channel |
| Lock-in in Experiment 2 at other thresholds, forecast contrasts of locked-in and other networks | `../experiment2/per_network.csv` | `experiment2_lock_in`: `thresholds`, `forecast_locked`, `forecast_others` |
| What classifiers recover after each removal | `followup_*.csv` | `networks`: `linear_z0` ... `nonlinear_z3` (0 intact, 1 linear removal, 2 removal of the mean code for each number of errors, 3 complete removal) |
| Lower bound G/3 (Table 1) | `followup_*.csv` | `networks`: `info_used`, `bound_margin` (cost of the linear removal minus the bound, above zero in all networks), and `transfer_used_...` at error rates on which the networks were not trained |
| Costs and contrasts after the removals (Table 1) | `followup_*.csv` | `networks`: `first_...` (linear), `second_...` (mean code for each number of errors) and `complete_...`. In Table 1: `first_cost`, `complete_cost`, `complete_choice_cost` |
| Covariation (Fig. 4c) | `followup_*.csv` | `networks`: `cov_history`, `composite_cov_history`, `difference_history`. `positive_differences`: number of the 72 networks above their composite |
| Intervention aimed at the forecast (Fig. 4a,b, "Fix forecast") | `followup_*.csv` | `networks`: `pinned_forecast` and `pinned_choice`, to be compared with `choice`, and `pinned_random_choice` for random displacements. The intervention does not reach the selector of a composite, so the open symbols in Fig. 4b show `choice` |
| Two weak networks trained further | `extra_*.csv`, `what = weak` | `weak_networks` |
| Ten times as many batches at 0.15 and 0.25 | `extra_*.csv`, `what = long`. In 17 of the 24 networks `forecast` lies between 0.9 and 1.7, in the others below 0.1. The mean of `dBrier0_A` in these 17 is 0.118 | none. `long_training` has the means over all eight networks of an architecture |
| Composites that share no network | `followup_*.csv`, `../experiment2/per_network.csv` | `disjoint_composites`, `experiment2_disjoint` |
| Bonferroni correction over the 24 planned comparisons of Experiment 2 | `../experiment2/per_network.csv` | `bonferroni`, `bonferroni_all_hold` |
| Complete removal with 256 histories | `average_*.csv` | none |

The follow-up analyses drew new test episodes, so their values for the intact code and the linear removal differ
slightly from those in `../experiment2/per_network.csv`.

## Columns

`lock_in.csv` has the training condition in `cell`. Its other columns are explained in `../experiment2/README.md`.

The columns of `extra_*.csv` have the same meaning as in `../experiment2/per_network.csv`. The networks with
`what = weak` were tested at 0.035 and 0.36, those with `what = long` at 0.15 and 0.25.

`followup_*.csv`:

| Column | Meaning |
|---|---|
| `cov_counts`, `cov_order`, `cov_history` | correlation of two log odds, that the read of A is wrong according to the forecast and that A is checked. Held fixed are the numbers of errors (as for `covariation` in Experiment 2), also their positions (linearly), or the whole history of errors. `composite_` marks composites |
| `sd_forecast`, `sd_choice` | standard deviation of these two log odds among episodes with the same history of errors |
| `linear_z0` ... `nonlinear_z3` | percentage of the information of the ideal observer that a linear or a nonlinear classifier recovers |
| `forecast`, `choice` | contrasts for A with the intact code, in percentage points |
| `var_forecast`, `cov_forecast`, `bias` | variance of the error probability that the network forecasts for A, its covariance with the error rate of A, and its mean minus the mean error rate |
| `info_used` | lower bound G/3 on the cost of a removal. G is the variance of the error rate of A minus the mean squared distance of the forecast from it, 2 `cov_forecast` - `var_forecast` - `bias` squared |
| `delta_bound` | squared forecast contrast divided by 12, the bound for calibrated forecasts |
| `..._forecast`, `..._choice` | contrasts after a removal (`first`, `second`, `complete`) or after the aimed intervention (`pinned`) |
| `..._cost` | rise in the Brier loss of the initial forecast, with the error rate of A in place of its sampled outcomes |
| `..._dBrier` | the same rise with the sampled outcomes |
| `..._choice_cost` | cost of the altered choices alone, computed with the sampled outcomes |
| `..._beyond_constant` | loss for A beyond that of a constant forecast |
| `..._other_targets` | change in the loss for B and C |
| `..._unequal` | change in decision loss for A with unequal error costs |
| `..._dAcc` | change in accuracy, in percentage points |
| `transfer_used_...` | `info_used` in a test at these error rates |
| `pinned_sd` | standard deviation of the forecast for A (log odds) after the aimed intervention, divided by that with the intact code |
| `pinned_length` | length of its displacement relative to that of the linear removal |
| `pinned_random_choice` | choice contrast after displacements of the same length in random directions |

Losses in `followup_*.csv` and `extra_*.csv` are multiplied by 1,000. They are means over the three targets, so a change
for A counts one third, except for `..._unequal`, which concerns A alone. `var_forecast`, `cov_forecast` and `bias` are
not multiplied.

`average_*.csv` has one row for each network and number of random histories (`histories`). `beyond_constant` is the loss
for A beyond that of a constant forecast. It is the sum of `variance`, `covariance` and `bias`: the variance of the
error probability that the network forecasts for A, minus twice its covariance with the error rate of A, and the squared
difference between the mean forecast and the mean error rate. All four are multiplied by 1,000 and divided by three.

## Keys of `summary.json`

A list of five numbers holds the mean, the lower and upper limit of the 95% t interval, the lowest and the highest
value. Lists under `bonferroni` hold the mean and the corrected limits.

| Key | Meaning |
|---|---|
| `exact` | exact interval for the share of locked-in networks, in percent |
| `thresholds` | number of networks locked in at each threshold |
| `prefer_A` | number of locked-in networks that check A |
| `forecast_locked`, `forecast_others` | mean forecast contrast of the locked-in networks and of the others |
| `choice_others` | lowest and highest choice contrast of the networks that are not locked in |
| `gain_preferred`, `gain_other` | value of a successful check of the preferred and of the other channel in the locked-in networks |
| `networks` | all columns of `followup_*.csv` and those in the next four rows |
| `bound_margin`, `bound_margin_complete` | `first_cost` and `complete_cost` minus `info_used` |
| `aimed_share`, `random_share` | percentage of the choice contrast that is lost after the aimed intervention and after the random displacements |
| `var_calibrated` | variance of the forecast in the units of `info_used`, equal to it if the forecasts are calibrated |
| `difference_...` | single network minus composite |
| `disjoint_composites`, `experiment2_disjoint` | composites 0+1, 2+3, ... The second has another list for 1+2, 3+4, ... |

## To run

Python 3.10, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3 and JAX 0.6.2, CPU only (`../requirements.txt`). In this folder

    python summarize.py

computes `summary.json` from the tables in a few seconds.

The other commands repeat the experiment. First move `params/` away, because `train` skips networks whose file is there.
The commands with `0 4` do a quarter of the work and have to be run with `1 4`, `2 4` and `3 4` as well:

    python experiment3.py train 0 4
    python experiment3.py evaluate
    python followup.py networks 0 4
    python followup.py extra 0 4
    python followup.py average 0 4

With four processes at the same time, `train` takes about 15 minutes, `networks` about 25, `extra` about 10 and the
others a minute or two. These times are rough and depend on the processor. New training does not repeat the stored
weights exactly, but the differences are small. In 19 networks that were trained again no weight differed by more than
0.0002.

`summarize.py` and `../figures/make_figures.py` join all files `followup_*.csv`, and `summarize.py` all files
`extra_*.csv`. A repetition should therefore be split in four as well, or start after the old files have been deleted.
