# Preserved accuracy can hide the loss of information that guides checking

Mehmet Çınar Özcan

Code, trained networks and results for the paper with this title: three simulation experiments and a new analysis of
published human data.

## The task

A learner receives signs, called reads, from three channels, A, B and C. The target of a read is the same sign or, with
a probability called the error rate of the channel, the opposite one. In every episode each channel has either a low or
a high error rate, and the learner is not told which. It sees 12 rounds of reads and targets. Then it gets one new read
from every channel, gives a probability for each target, asks for a check of A or of B and revises its forecast. A check
that succeeds shows whether the new read of that channel is right. How likely each check is to succeed is known
beforehand.

The learners are small neural networks with three parts. An encoder turns the history into a code, which a predictor
uses for the forecasts and a selector for the choice of the check. The experiments ask what happens to forecasts,
choices and accuracy when information about the reliability of one channel is removed from the code, and why networks
that pick their own checks often end up checking a single channel.

## Contents

| Folder | Content |
|---|---|
| [experiment1](experiment1/) | 24 networks and an exploratory continuation of their training (PyTorch) |
| [experiment2](experiment2/) | 504 networks in seven conditions (JAX). Four cross who picks the checks in training, the network or chance, with what trains the encoder, both outputs or prediction alone. The other three use random checks and prediction alone at narrower pairs of error rates. Also the ideal observer |
| [experiment3](experiment3/) | 288 networks in four conditions that separate what the predictor and the selector learn from, and follow-up analyses of Experiment 2 (JAX) |
| [human_data](human_data/) | Data from 58 people: what their confidence ratings are worth, and what an observer with their sensitivities loses without knowing how reliable the evidence is |
| [figures](figures/) | The six figures, and the script for Figures 3 to 6 |

The first four folders have a README that says where the results come from, explains the columns and lists the commands.
The plans of the three experiments are [experiment1/plan.md](experiment1/plan.md),
[experiment2/plan.md](experiment2/plan.md) and [experiment3/plan.md](experiment3/plan.md). They are local records. None
was registered publicly.

Two things are not included. A pilot with 80 other networks preceded Experiment 2 and is not part of the results. The
parameters of the 26 networks that were trained longer in the follow-up analyses were not saved. Their results are in
`experiment3/extra_*.csv` and not in the table below.

## The networks of the three experiments in one table

`networks.csv` has one row for each of the 816 networks. All values come from tests at the error rates on which the
network was trained. `conditions.csv` has the counts and means for each of the 12 conditions. Both are written by
`make_tables.py`.

| Column | Meaning |
|---|---|
| `experiment`, `condition`, `architecture`, `run` | identify the network. `initial` is the initial training in Experiment 1, the README files of Experiments 2 and 3 explain the other conditions |
| `risk_low`, `risk_high` | the two error rates |
| `mean_p_check_A` | mean probability of checking A |
| `locked_in` | 1 if that probability is above 0.95 or below 0.05. The threshold was set after Experiment 1 |
| `forecast_A_pp` | forecast contrast: fall in the probability assigned to the read of A when its error rate is high, in percentage points |
| `choice_A_pp` | choice contrast: rise in the probability of checking A when its error rate is high, in percentage points |
| `initial_brier` | Brier loss before the check, averaged over the three targets |
| `source_csv`, `weights_npz` | table with the full results, and trained parameters |
| `continuation_csv`, `continuation_npz` | the same for the continuation in Experiment 1 |

Within an experiment, networks with the same architecture and run share their initial weights and the random numbers
behind their episodes, so a comparison of two conditions should be paired by architecture and run. In Experiment 3 the
networks of `random_self` and `random_random` differ only in their selector. Their forecasts and Brier losses are
therefore identical.

In `conditions.csv`, `networks` is the number of networks and `locked_in` the number of those that are locked in, also
for each architecture (`locked_MLP`, `locked_CNN`, `locked_GRU`) and as a percentage (`locked_percent`).
`mean_forecast_A_pp` and `mean_choice_A_pp` are the means of the two contrasts over all networks of the condition.

## To run

Experiment 1 needs its own environment with Python 3.12 and PyTorch ([requirements](experiment1/requirements.txt)).
Everything else runs in one environment with Python 3.10, JAX, SciPy, pandas and Matplotlib
([requirements](requirements.txt)). The two files give the exact versions, and no GPU is needed. After

    python -m pip install -r requirements.txt

these commands, which train no networks, take less than a minute together:

    python make_tables.py
    python experiment2/summarize.py
    python experiment2/observer.py
    python experiment3/summarize.py
    python figures/make_figures.py

Scripts write into their own folder and replace the files there. The last digits of a result can change with the
processor and the versions of the libraries. Networks that are trained again can differ more, see the end of
[experiment2/README.md](experiment2/README.md).

## Figures

Figure 1 is a drawing of the task and the networks. The values in Figure 2 are in
[experiment1/results/fig2.csv](experiment1/results/fig2.csv). The figure numbers the runs of each architecture from 1 to
8, the tables and file names from 0 to 7. Figures 3 to 6 were drawn with Matplotlib 3.11.2 and the font Liberation Sans.
With another version, or with Arial or Helvetica, text and symbols shift slightly. On a computer without any of these
fonts the script uses DejaVu Sans, which is wider, and some labels overlap.
