# Experiment 1

Twenty-four networks, eight of each architecture. In file names and tables `mlp` is the multilayer perceptron, `conv`
the temporal convolutional network (CNN) and `gru` the gated recurrent unit, and `run` goes from 0 to 7. Each network
was trained in two phases:

- `first`: the initial training, in which the network learned from the checks it had picked itself.
- `balanced`: the exploratory continuation. The encoder stayed frozen, and predictor and selector were trained again
  with random checks.

Networks with the same `run` were tested in the same episodes in all three architectures. The two phases have different
test episodes.

[plan.md](plan.md) holds the plan, written before the first training, and three later additions, in English translation.

| File | Content |
|---|---|
| `model.py` | Task and networks (PyTorch) |
| `train.py` | Initial training: `weights/<arch>_<run>.npz`, `results/train_*.csv` |
| `continuation.py` | Continuation: `weights/balanced_*.npz`. It also evaluates both phases, as `evaluate.py` does |
| `evaluate.py` | Interventions on the history code (the 40 outputs of the encoder) and the measures taken under each of them, for the trained networks of both phases: `results/first_*.csv`, `results/balanced_*.csv` |
| `summarize.py` | Means, intervals, planned criteria and the values of Figure 2: `results/summary.csv`, `criteria.csv`, `fig2.csv` |
| `triplets.py` | Matched triplets of episodes: `results/triplets_*.csv` |
| `retest.py` | The removal of A repeated in new episodes: `results/retest*.csv` |
| `forecast_loss.py` | Loss of the forecast for A at each error rate: `results/forecast_loss*.csv` |
| `observer.py` | Ideal observer and simpler rules for choosing a check: `results/observer.csv` |
| `error_ranking.py` | How well forecasts rank right and wrong answers, and the choices of the networks against other rules: `results/error_ranking*.csv`, `choice_rules.csv` |
| `check.py` | Tests of the weights and the tables. Writes nothing |
| `SHA256SUMS` | Checksums of all files in `results/` and `weights/` |

## Where each result comes from

All tables are in `results/`. They give contrasts and changes in accuracy as proportions, except for `fig2.csv`, which
has percentage points like the paper.

| In the paper | Table | Rows and columns |
|---|---|---|
| Contrasts of each network (Fig. 2) | `fig2.csv` | one row per network |
| 15 of 24 networks locked in | `fig2.csv` | `first_probability_A` above 0.95 or below 0.05 (6 MLP, 4 CNN, 5 GRU). The interval is `scipy.stats.binomtest(15, 24).proportion_ci()`, with SciPy from `../requirements.txt` |
| Mean contrasts with the intact code | `summary.csv` | `phase=first` or `balanced`, `transfer=0`, `mode=intact`: `monitor_A` (forecast), `sense_A` (choice) |
| Planned criteria | `criteria.csv` | `phase=first`, `transfer=0`, `mode=erase_A` |
| Cost of the altered choices in the initial networks | `summary.csv` | the same rows, `policy_cost` |
| Contrasts after removal of A | `summary.csv` | `phase=balanced`, `transfer=0`, `mode=erase_A`: `monitor_A`, `sense_A` |
| Contrasts after removal of C or a random displacement | `summary.csv` | the same with `mode=erase_C`, `random` or `rand_in` |
| Table 1, continued networks | `summary.csv` | `phase=balanced`, `transfer=0`, `mode=erase_A`: `d_brier_pre` and `policy_cost`, multiplied by 1,000 |
| Changes in accuracy | `summary.csv` | the same rows, `d_acc_pre`, `d_acc_A`, `d_acc_B`, `d_gain_A`, `d_gain_B` |
| Test at 0.10 and 0.30 without retraining | `summary.csv`, `criteria.csv` | `phase=balanced`, `transfer=1`, `mode=erase_A`: `d_brier_pre`, `brier_eq` |
| Choices in matched triplets | `triplets_summary.csv` | `mode=erase_A`, `match_gap` |
| AUROC of the forecasts, pooled and at a fixed error rate | `error_ranking_summary.csv` | `phase=balanced`, `test=matched`: `auc`, `within_risk` |
| AUROC of the number of past errors | `error_ranking_exact.csv` | `group=triplets`, `auc_by_A` |
| Two-error rule against the selectors | `error_ranking_summary.csv` | `phase=balanced`, `test=choice`, `threshold_minus_net` |

The values for the ideal observer in the paper, including the last column of Table 1, come from
[../experiment2/observer.json](../experiment2/observer.json). `results/observer.csv` compares more rules for the same
task. Its rule `public_blind_A` values a check of A like an observer whose forecast for A has lost the history as well.
It checks A more often (66% of the episodes) than an observer that lacks the history only when it chooses (60%). Its
`choice_component` (2.28 when multiplied by 1,000, with `group=all` and `profile=pooled`) is therefore larger than the
cost of the choice alone in Table 1 (2.12).

## Columns

### `first_*.csv` and `balanced_*.csv`

Each file has 16 rows, eight versions of the code at the error rates of the training (`transfer=0`) and the same eight
at 0.10 and 0.30 (`transfer=1`).

| `mode` | History code that the predictor and the selector received |
|---|---|
| `intact` | unchanged |
| `erase_A`, `erase_B`, `erase_C` | that channel removed |
| `half_A` | half of the displacement of `erase_A` |
| `equal_B` | moved along the direction of B by the length of `erase_A` |
| `random`, `rand_in` | moved in a random direction by the same length, for `rand_in` toward the mean code |

| Column | Meaning |
|---|---|
| `choice_A` | mean probability of checking A |
| `sense_A`, `sense_B` | choice contrast: rise in the probability of checking a channel when its error rate is high |
| `sense_C` | effect of the error rate of C on the probability of checking A |
| `monitor_A` ... `monitor_C` | forecast contrast: fall in the probability assigned to the read when the error rate is high |
| `hitgap_A` ... `hitgap_C` | difference in that probability between correct and wrong reads |
| `policy_cost` | loss added by the altered choices when the forecasts stay intact |
| `random_gain` | advantage of the choices over random ones when the forecasts stay intact |
| `clean_dominance` | probability of picking the check that is better in the episode, judged by the intact forecasts |
| `full_loss`, `full_acc` | Brier loss and accuracy after the check, with the altered code for both outputs |
| `train_policy_loss` | `full_loss` with the floor of 0.1 on the choice probabilities that was used in training |
| `choose_balanced`, `choose_favorA`, `choose_favorB` | probability of checking A when checks of A and B succeed with probabilities (1, 1), (1, 0.4) or (0.4, 1). `value_shift` is the second minus the third |
| `only_A` ... `only_C` | probability of checking A in episodes in which only A, only B or only C has the high error rate. `only_equal_...` is the same with equal success probabilities |
| `first_A` ... `first_C`, `raw_A` ... `raw_C` | accuracy of the initial forecasts and of the reads in these episodes, over all three targets |
| `acc_...`, `brier_...` | accuracy and Brier loss without a check (`pre`) and with A or B imposed. A second letter names a single target |
| `gain_...`, `learn_...` | improvement in accuracy and in Brier loss through the imposed check |
| `dose`, `cos_AB`, `cos_AC` | length of the displacement, cosine between the directions of the channels |

### `fig2.csv`, `summary.csv`, `criteria.csv` and `retest*.csv`

`fig2.csv` holds the contrasts for A with the intact code, `..._monitor_pp` for the forecast and `..._choice_pp` for the
choice, after the initial training (`first_...`) and after the continuation (`balanced_...`). `first_probability_A` is
`choice_A` after the initial training.

`summary.csv` holds means over the eight networks with 95% t intervals. `positive` counts the networks with a positive
value. The prefix `d_` marks differences from the intact code, and `vs_random_`, `vs_rand_in_`, `vs_equal_B_` and
`vs_erase_C_` differences from that control. `sense_specific` and `monitor_specific` give how much more the contrast for
A fell than that for B, and `reversal` is `only_equal_A` minus `only_equal_B`.

`criteria.csv` shows for each architecture which criteria the removal of A (`erase_A`) and its half (`half_A`) met:

| Column | Criterion, with 95% intervals over the eight networks |
|---|---|
| `before` | both contrasts for A and `random_gain` above zero with the intact code |
| `monitor`, `choice` | the removal lowers the forecast contrast and the choice contrast |
| `utility` | the altered choices have a cost |
| `matched_random` | these three effects exceed those of the random displacement |
| `source` | both contrasts fall more for A than for B |
| `acc_eq`, `brier_eq` | all changes in accuracy within 1 percentage point, all changes in Brier loss within 0.005 |
| `all_primary` | all of the above |
| `equal_B` | both contrasts fall more than with `equal_B` |
| `acc_channel_eq`, `brier_channel_eq` | the tolerances for each target separately |
| `collapsed_runs`, `worse_choice_runs` | number of networks locked in, and with a positive cost of the altered choices |

The controls `random` and `equal_B` have the full length for `half_A` too. A random control of half the length
(`half_random`) is in `retest*.csv` and `triplets_*.csv`.

`retest.csv` uses the names of `balanced_*.csv` and holds the continued networks. In `retest_summary.csv` the mean and
its interval describe a difference, the value under `mode` minus the value under `control`.

### `triplets_*.csv`

Continued networks only. In a triplet the same errors occur with the high error rate in A, in B and in C.

| Column | Meaning |
|---|---|
| `match_A` ... `match_C` | probability of checking A when A, B or C has the high error rate. `match_gap` is `match_A` minus `match_B` |
| `match_fraction`, `restricted_gap` | share of triplets in which the network was equally often right in all three episodes, and `match_gap` in these |
| `pre_A` ... `pre_C` | accuracy of the initial forecasts over all three targets when A, B or C has the high error rate |
| `hard_A`, `own_brier` | accuracy and Brier loss for the target of A in all episodes |
| `type2_A`, `type2_B` | AUROC of the confidence in the answers to A and to B. The answer is the target that the initial forecast makes more likely |
| `cost_A` | loss for the target of A when errors have unequal costs |
| `weighted_choice` | cost of the altered choices |

In `triplets_summary.csv` the prefix `d_` marks differences from the intact code.

### `forecast_loss*.csv`

Forecasts for A by the continued networks with the intact code (`intact`) and after removal of A (`ablated`). `delta` is
the second minus the first. In `forecast_loss_summary.csv` the mean and its interval refer to `delta`.

| `metric` | Meaning |
|---|---|
| `risk0`, `risk1` | loss at the low and at the high error rate |
| `estimated0`, `estimated1` | mean forecast that the read is wrong, at the low and at the high error rate |
| `empirical` | loss over all episodes |
| `bayes` | loss expected by an ideal observer that knows the two error rates of the test |
| `excess` | mean squared distance from the forecast of this observer |

### `error_ranking*.csv` and `choice_rules.csv`

The answer of a network is the target that its initial forecast makes more likely. `error_ranking.csv` holds areas under
the ROC curve (AUROC) for right and wrong answers to A, in 12,288 episodes with all patterns of error rates
(`test=factorial`) and, for the continued networks, in the matched triplets (`test=matched`).

| Column | Meaning |
|---|---|
| `auc` | answers ranked by the confidence of the network, max(*p*, 1 - *p*) |
| `count_for_network` | the same answers ranked by the number of past errors in A, fewer errors first |
| `net_minus_count` | `auc` minus `count_for_network` |
| `count_for_raw` | reads instead of answers, ranked by the number of past errors |
| `within_low`, `within_high`, `within_risk` | `auc` at the low error rate, at the high one, and over pairs with the same error rate |
| `within_count`, `within_count_raw_target` | over pairs with the same number of past errors, for the answers and for the reads |
| `disagreement`, `acc` | how often answer and read differ, accuracy of the answers |

`choice_rules.csv` gives the Brier loss after the check when the forecasts are those of the network and the check is
chosen by its own selector (`net`), at random, by the two-error rule (`threshold`) or by the ideal observer (`bayes`).
The two-error rule treats a channel as unreliable after two or more errors and takes the check with the larger expected
gain. A negative `threshold_minus_net` means that the rule did better.

`error_ranking_summary.csv` has the means of both tables, those of `choice_rules.csv` with `test=choice`. The 95% t
interval goes from `lo` to `hi`, and `pos` counts the networks with a positive value.

`error_ranking_exact.csv` has exact values for an observer that always answers with the read: the accuracy for A
(`accuracy`) and the AUROC when its answers are ranked by the number of past errors in A or in B, fewer errors first
(`auc_by_A`, `auc_by_B`). `group` names the episodes: `full` for all combinations of error rates in A and B, `triplets`
for the matched triplets, and `A_low_triplets` or `A_high_triplets` for only those episodes of the triplets in which A
has the low or the high error rate.

### `observer.csv` and `train_*.csv`

The groups, rules and columns of `observer.csv` are described in `observer.py`.

`train_*.csv` gives the seed and the number of parameters of each network, the loss before the check (`base`), the loss
after it (`final`) and the share of checks of A (`pA`) in the first 100 batches (`early_`) and in the last 200
(`late_`), and the time in seconds. In training each check had a probability of at least 0.1, so `late_pA` stays near
0.1 or 0.9 in networks that are locked in.

## To run

Python 3.12, NumPy 2.3.5 and PyTorch 2.10.0, CPU only. In this folder:

    python -m pip install -r requirements.txt
    python check.py
    sha256sum -c SHA256SUMS

On Windows `sha256sum` comes with Git Bash. On macOS the last command is `shasum -a 256 -c SHA256SUMS`.

The analyses replace their tables in `results/`. `summarize.py` starts from `first_*.csv` and `balanced_*.csv`,
`observer.py` needs no input, and the others use the trained networks in `weights/`. Together they take a few minutes.

    python evaluate.py
    python summarize.py
    python triplets.py
    python retest.py
    python forecast_loss.py
    python observer.py
    python error_ranking.py

New training replaces the files in `weights/`, and the analyses have to be repeated afterwards. Each of the first two
commands trains half of the networks in about 7 minutes. They can run at the same time.

    python train.py 0 2
    python train.py 1 2
    python continuation.py

On Windows 11 a complete repetition with these versions gave the same weights and tables to the last digit, except for
the running times in `train_*.csv`, whose checksums therefore change. Other processors can give slightly different
numbers.
