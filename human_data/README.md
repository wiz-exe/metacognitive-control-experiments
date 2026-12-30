# Published human data and the signal detection observer

The data come from 58 people who saw a masked grating or a field of moving dots, reported its orientation or direction
and rated their confidence in every answer. Both tasks had five levels of difficulty. `human_data.py` computes what an
observer with the sensitivities of these people loses in accuracy and in Brier loss without knowing how reliable the
evidence of a trial is, and how much their own ratings help to predict which answers are right.

The trials were published with

> Hellmann S, Zehetleitner M, Rausch M (2023) Simultaneous modeling of choice, confidence, and response time in visual
> perception. Psychol Rev 130:1521-1543. https://doi.org/10.1037/rev0000411

and are not included here. The analysis used three files from the repository
[SeHellmann/SeqSamplingConfidenceModels](https://github.com/SeHellmann/SeqSamplingConfidenceModels), commit `4d1c468`:

| Data set | File |
|---|---|
| `masked orientation` | [Exp1_KonfMaskTime/dataKonfMaskTime.csv](https://github.com/SeHellmann/SeqSamplingConfidenceModels/blob/4d1c4681cd9aa8d6885a6dada36c6265adbb0a19/Exp1_KonfMaskTime/dataKonfMaskTime.csv) |
| `motion, short` | [Exp2_RDK/JRRDK/dataJRRDK.csv](https://github.com/SeHellmann/SeqSamplingConfidenceModels/blob/4d1c4681cd9aa8d6885a6dada36c6265adbb0a19/Exp2_RDK/JRRDK/dataJRRDK.csv) |
| `motion, long` | [Exp2_RDK/KonfRDKtime/dataKonfRDKTime.csv](https://github.com/SeHellmann/SeqSamplingConfidenceModels/blob/4d1c4681cd9aa8d6885a6dada36c6265adbb0a19/Exp2_RDK/KonfRDKtime/dataKonfRDKTime.csv) |

Put them side by side in one folder and run, with the path of that folder,

    python human_data.py FOLDER

which takes a few seconds and needs the packages in `../requirements.txt`. It writes

| File | Content |
|---|---|
| `human_data.csv` | One row per person |
| `human_data.json` | Means with 95% t intervals for all people and for each data set, medians for the numbers of trials, and the example with sensitivities of 1 and 3 |

and prints the exclusions. Of 64 people with 69,497 trials, 6 people with fewer than 640 trials (2,872 trials) are left
out, and 538 responses that took longer than the mean of the person plus 4 SD. No response was faster than 0.3 s, the
other limit that Hellmann et al. used. The remaining 58 people have 66,087 trials.

## Where each result comes from

The means and medians over all people are under `all` in `human_data.json`, with the names of the columns.

| In the paper | Columns or keys |
|---|---|
| Observer that does not know the reliability (Fig. 6b,c) | `reliability_accuracy`, `reliability_accuracy_70`, `reliability_brier` |
| Value of the ratings (Fig. 6b,c) | `confidence_accuracy`, `confidence_brier`, `answers_never_reversed` |
| Gain from an option to decline (not in the figure) | `confidence_reward` |
| Numbers of trials | `trials_accuracy_70`, `trials_brier`, `trials_reward` |
| Sensitivities of 1 and 3 with priors from 50 to 80% | `example` |

## Columns

| Column | Meaning |
|---|---|
| `experiment`, `participant`, `trials` | data set, number of the person in it, and trials left after the exclusions |
| `d_1` ... `d_5` | sensitivity at the five levels of difficulty, hardest first, from hits and false alarms |
| `accuracy`, `model_accuracy` | percentage of right answers of the person, and of the observer with the same sensitivities |
| `reliability_accuracy`, `reliability_brier` | what the observer loses in accuracy (percentage points) and in Brier loss (multiplied by 1,000) without knowledge of the reliability. The suffix `_70` marks priors of 70:30 |
| `confidence_brier` | fall in Brier loss that the ratings bring, multiplied by 1,000 |
| `confidence_accuracy` | change in accuracy (percentage points) when answers are reversed whose rating marks them as more likely wrong than right |
| `confidence_reward` | gain from an option to decline for a sure reward equal to the mean accuracy of the person (percentage points) |
| `trials_brier`, `trials_reward`, `trials_accuracy_70` | trials per session needed to show, with 90% power, that a person's ratings have lost all value (`brier`, `reward`), or that the observer no longer knows the reliability (`accuracy_70`), when two sessions are compared |

## Details of the estimates

- For the sensitivities 0.5 is added to every cell of hits, misses, false alarms and correct rejections. Negative values
  are set to zero (16 of 290).
- The value of the ratings is estimated by tenfold cross-validation with a fixed seed. Two trials at the mean accuracy
  of the person are added to every rating before its accuracy is computed. The number of people whose answers are never
  reversed (48 of 58) depends slightly on how the trials fall into the folds.
- `trials_brier` is `inf` for one person (motion, short, participant 32), whose ratings did not lower the Brier loss.
