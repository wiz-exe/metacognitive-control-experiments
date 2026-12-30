"""Value of confidence ratings in published human data, and losses of a signal detection observer that
does not know how reliable the evidence of a trial is.

    python human_data.py FOLDER

FOLDER holds three data files side by side, without the subfolders of their source. They were published
with Hellmann S, Zehetleitner M, Rausch M (2023) Psychol Rev 130:1521-1543 at
https://github.com/SeHellmann/SeqSamplingConfidenceModels (commit 4d1c468):

    dataKonfMaskTime.csv   from Exp1_KonfMaskTime, orientation of masked gratings, five delays of the mask
    dataJRRDK.csv          from Exp2_RDK/JRRDK, direction of moving dots, five coherences
    dataKonfRDKTime.csv    from Exp2_RDK/KonfRDKtime, the same task with more sessions

Writes human_data.csv (one row per person) and human_data.json (means with 95% t intervals, medians
for the numbers of trials) and prints the size of the sample and the exclusions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
FILES = {  # file and column of the difficulty
    "masked orientation": ("dataKonfMaskTime.csv", "SOA"),
    "motion, short": ("dataJRRDK.csv", "coherence"),
    "motion, long": ("dataKonfRDKTime.csv", "coherence"),
}
FOLDS = 10
SEED = 20270102
UNEQUAL_PRIOR = 0.7
POWER = (stats.norm.ppf(0.975) + stats.norm.ppf(0.90)) ** 2  # two-sided test at 5% with 90% power


def load(folder):
    """Trials that remain after the exclusions of Hellmann et al. Prints what was left out.

    A person needs at least 640 trials. Of these people, trials with 0.3 s < rt < mean + 4 SD of their
    own response times are kept.
    """
    kept, people = [], []
    n_people, n_trials, few, fast, slow = 0, 0, 0, 0, 0
    for name, (file, level) in FILES.items():
        d = pd.read_csv(Path(folder) / file).rename(columns={level: "level"})
        d["experiment"] = name
        n_trials += len(d)
        for _, g in d.groupby("participant"):
            n_people += 1
            if len(g) < 640:
                few += len(g)
                continue
            limit = g.rt.mean() + 4 * g.rt.std()
            fast += int((g.rt <= 0.3).sum())
            slow += int((g.rt >= limit).sum())
            g = g[(g.rt > 0.3) & (g.rt < limit)]
            kept.append(g[["experiment", "participant", "level", "stimulus", "response", "correct", "rating"]])
            people.append(dict(age=g.age.iloc[0], gender=str(g.gender.iloc[0])[0]))
    people = pd.DataFrame(people)
    print(f"{n_people} people with {n_trials} trials, {n_people - len(people)} people with {few} trials left out")
    print(f"{fast} fast and {slow} slow responses left out")
    women, men = (people.gender == "w").sum(), (people.gender == "m").sum()
    print(f"{len(people)} people remain, {women} women and {men} men, "
          f"{people.age.min()} to {people.age.max()} years old")
    return pd.concat(kept, ignore_index=True)


def cross_validate(d, rng):
    """Probability of a correct answer given the rating, and without it, from the other nine folds."""
    correct = d.correct.to_numpy(float)
    rating = d.rating.to_numpy(int)
    fold = rng.permutation(len(d)) % FOLDS
    with_rating, without = np.zeros(len(d)), np.zeros(len(d))
    for j in range(FOLDS):
        train, test = fold != j, fold == j
        mean = correct[train].mean()
        n = np.bincount(rating[train], minlength=6)
        right = np.bincount(rating[train], weights=correct[train], minlength=6)
        without[test] = mean
        with_rating[test] = ((right + 2 * mean) / (n + 2))[rating[test]]  # two trials at the mean added
    return correct, with_rating, without


def sensitivities(d):
    """d' at each level from hits and false alarms, with 0.5 added to every cell. Can be negative."""
    first = d.stimulus == sorted(d.stimulus.unique())[0]
    says_first = d.response == sorted(d.response.unique())[0]
    out = []
    for _, g in d.groupby("level"):
        s, r = first[g.index], says_first[g.index]
        hits = ((s & r).sum() + 0.5) / (s.sum() + 1)
        false_alarms = ((~s & r).sum() + 0.5) / ((~s).sum() + 1)
        out.append(stats.norm.ppf(hits) - stats.norm.ppf(false_alarms))
    return np.array(out)


def observer(d_prime, weight, prior=0.5, n=40001):
    """Loss of an observer that knows how often each sensitivity occurs, but not which one a trial has.

    The evidence is x ~ N(+-d/2, 1), and d takes the values d_prime with the frequencies weight. The
    informed observer knows d on every trial. The other one knows only the frequencies. Returns the
    accuracy of the informed observer and what the other one loses in accuracy and in Brier loss.
    """
    x = np.linspace(-12, 12, n)
    dx = x[1] - x[0]

    def density(mean):
        return np.exp(-0.5 * (x - mean) ** 2) / np.sqrt(2 * np.pi)

    first = np.stack([prior * density(d / 2) for d in d_prime])
    second = np.stack([(1 - prior) * density(-d / 2) for d in d_prime])
    known = first / np.maximum(first + second, 1e-300)
    mixed_first, mixed_second = (weight[:, None] * first).sum(0), (weight[:, None] * second).sum(0)
    unknown = np.broadcast_to(mixed_first / np.maximum(mixed_first + mixed_second, 1e-300), known.shape)

    def total(y):
        return float((weight[:, None] * y).sum() * dx)

    def accuracy(belief):
        return total(np.where(belief > 0.5, first, np.where(belief < 0.5, second, (first + second) / 2)))

    return accuracy(known), accuracy(known) - accuracy(unknown), total((first + second) * (known - unknown) ** 2)


def trials_needed(var_before, var_after, effect):
    """Trials in each of two sessions of one person to detect the effect."""
    return POWER * (var_before + var_after) / effect ** 2 if effect > 0 else np.inf


def analyze_person(d, rng):
    """One row of human_data.csv, the number of negative sensitivities and the number of reversed answers."""
    correct, p, mean = cross_validate(d, rng)
    loss_without, loss_with = (mean - correct) ** 2, (p - correct) ** 2
    reward = np.where(p > mean, correct, mean)  # declines for a sure reward when confidence is below the mean
    reversed_answers = p < 0.5

    raw = sensitivities(d)
    d_prime = np.maximum(raw, 0.0)
    weight = d.groupby("level").size().to_numpy() / len(d)
    accuracy, lost, brier = observer(d_prime, weight)
    accuracy_70, lost_70, brier_70 = observer(d_prime, weight, UNEQUAL_PRIOR)
    left_70 = accuracy_70 - lost_70

    row = dict(
        trials=len(d),
        accuracy=100 * correct.mean(),
        confidence_accuracy=100 * (np.where(reversed_answers, 1 - correct, correct) - correct).mean(),
        confidence_brier=1e3 * (loss_without - loss_with).mean(),
        confidence_reward=100 * (reward - correct).mean(),
        trials_brier=trials_needed(loss_without.var(), loss_with.var(), (loss_without - loss_with).mean()),
        trials_reward=trials_needed(correct.var(), reward.var(), (reward - correct).mean()),
        model_accuracy=100 * accuracy,
        reliability_accuracy=100 * lost,
        reliability_brier=1e3 * brier,
        reliability_accuracy_70=100 * lost_70,
        reliability_brier_70=1e3 * brier_70,
        trials_accuracy_70=trials_needed(accuracy_70 * (1 - accuracy_70), left_70 * (1 - left_70), lost_70),
        **{f"d_{j}": v for j, v in enumerate(d_prime, 1)},
    )
    return row, int((raw < 0).sum()), int(reversed_answers.sum())


def summarize(table):
    """Mean and 95% t interval of every column, and medians for the numbers of trials."""
    out = dict(n=len(table))
    for column in table.columns.drop(["experiment", "participant", "trials"]):
        x = table[column].to_numpy(float)
        if column.startswith("trials_"):
            out[column] = float(np.median(x))
        else:
            h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
            out[column] = [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]
    return out


def example(prior):
    """An observer whose evidence has a sensitivity of 1 or 3 with equal frequency."""
    accuracy, lost, brier = observer(np.array([1.0, 3.0]), np.array([0.5, 0.5]), prior)
    return dict(accuracy=100 * accuracy, accuracy_lost=100 * lost, brier_added=1000 * brier)


def main(folder):
    rng = np.random.default_rng(SEED)
    rows, negative, n_reversed = [], 0, []
    for (experiment, participant), d in load(folder).groupby(["experiment", "participant"], sort=False):
        row, n_negative, n = analyze_person(d, rng)
        rows.append(dict(experiment=experiment, participant=participant, **row))
        negative += n_negative
        n_reversed.append(n)
    table = pd.DataFrame(rows)
    print(f"{table.trials.sum()} trials remain")
    print(f"{negative} of {5 * len(table)} sensitivities are negative and set to zero")
    print(f"{sum(n_reversed)} answers of {np.count_nonzero(n_reversed)} people reversed by their ratings")

    out = dict(people=len(table), trials=int(table.trials.sum()), all=summarize(table))
    for name, group in table.groupby("experiment", sort=False):
        out[name] = summarize(group)
    out["answers_never_reversed"] = int((table.confidence_accuracy.abs() < 1e-9).sum())
    out["example"] = {f"prior {prior:g}": example(prior) for prior in (0.5, 0.6, 0.7, 0.8)}
    table.round(4).to_csv(HERE / "human_data.csv", index=False, lineterminator="\n")
    (HERE / "human_data.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
