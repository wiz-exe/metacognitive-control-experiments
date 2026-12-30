"""Means, intervals and counts of Experiment 2.

    python summarize.py

Reads per_network.csv, writes summary.json and prints the main results. An interval is a list with
the mean and the limits of the two-sided 95% t interval. Most entries have three of them, over the
24 networks of the MLP, the CNN and the GRU. gain_preferred, gain_other and gain_difference have
one, over all locked-in networks of the condition. locked counts these networks in each
architecture, and exact95 is the exact interval for their proportion.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ARCHS = ("MLP", "CNN", "GRU")
WIDE = "0.035/0.36"
REFERENCE = "random_predonly"
MAIN_CONDITIONS = ("self_joint", "self_predonly", "random_joint", "random_predonly")
TRAINED_AT = {WIDE: REFERENCE, "0.07/0.33": REFERENCE + "_07_33",
              "0.1/0.3": REFERENCE + "_10_30", "0.15/0.25": REFERENCE + "_15_25"}

AFTER_REMOVAL = ("forecast", "choiceA", "choiceB", "dBrier0", "dBrierA", "dBrierB", "dBrier0_targetA",
                 "dAcc0", "dAccA", "dAccB", "dUnequal", "choice_cost", "total_cost")
REMOVAL_COLUMNS = (["forecast", "choiceA", "choiceB"]
                   + [f"{measure}_{x}" for x in "ABCR" for measure in AFTER_REMOVAL]
                   + ["gain_random", "gain_offer", "behind_threshold", "covariation"])
PAIR_COLUMNS = ("dBrier0_A", "dBrierA_A", "dBrierB_A", "dAcc0_A", "dAccA_A", "dAccB_A",
                "forecast", "forecast_A", "choiceA", "choiceA_A", "dUnequal_A")
TRANSFER_COLUMNS = ("dBrier0_A", "dBrierA_A", "forecast", "choiceA", "dAcc0_A")


def interval(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]


def clopper_pearson(k, n):
    low = float(stats.beta.ppf(0.025, k, n - k + 1)) if k else 0.0
    high = float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return [low, high]


def per_arch(d, column):
    return [interval(d[d.arch == arch][column]) for arch in ARCHS]


def text(intervals, digits=1):
    return " | ".join(f"{m:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]" for m, low, high in intervals)


def lock_in(d):
    """Networks that check one channel with a mean probability above 95%, and the value of a successful check."""
    counts = [int(d[d.arch == arch].locked.sum()) for arch in ARCHS]
    out = dict(locked=counts, locked_total=sum(counts), exact95=clopper_pearson(sum(counts), len(d)),
               choice=per_arch(d, "choiceA"), forecast=per_arch(d, "forecast"), min_choice=float(d.choiceA.min()))
    locked = d[d.locked]
    if len(locked):
        prefers_a = locked.mean_pi > 0.5
        preferred = np.where(prefers_a, locked.validA, locked.validB)
        other = np.where(prefers_a, locked.validB, locked.validA)
        out.update(
            prefer_A=int(prefers_a.sum()),
            least_extreme=float(np.maximum(locked.mean_pi, 1 - locked.mean_pi).min()),
            gain_preferred=interval(preferred),
            gain_other=interval(other),
            gain_difference=interval(preferred - other),
            max_abs_choice_locked=float(locked.choiceA.abs().max()),
            min_choice_flexible=float(d[~d.locked].choiceA.min()),
        )
    return out


def main():
    d = pd.read_csv(HERE / "per_network.csv")
    d["locked"] = (d.mean_pi > 0.95) | (d.mean_pi < 0.05)

    def rows(condition, kind="single", risks=None):
        s = d[(d.condition == condition) & (d.kind == kind)]
        return s if risks is None else s[s.test_risks == risks]

    out = {}
    print("Lock-in and choice contrast (MLP | CNN | GRU)")
    for condition in MAIN_CONDITIONS:
        r = out[condition] = lock_in(rows(condition))
        print(f"  {condition:16s} locked in {r['locked']}, choice contrast {text(r['choice'])}")
    reference = rows(REFERENCE)
    out["reference_gain_A_minus_B"] = [
        interval((reference.validA - reference.validB)[reference.arch == arch]) for arch in ARCHS]

    print("Linear removal of A at 0.035/0.36")
    for kind in ("single", "composite"):
        out[kind] = {c: per_arch(rows(REFERENCE, kind), c) for c in REMOVAL_COLUMNS}
        for c in ("forecast", "forecast_A", "choiceA", "choiceA_A", "dBrier0_A", "choice_cost_A", "covariation"):
            print(f"  {kind:10s} {c:14s} {text(out[kind][c], 2)}")
    single, composite = (rows(REFERENCE, kind).set_index(["arch", "network"]).covariation
                         for kind in ("single", "composite"))
    out["covariation_difference"] = [interval((single - composite)[arch]) for arch in ARCHS]
    print(f"  covariation, single minus composite {text(out['covariation_difference'], 3)}")

    print("Change in Brier loss (x 1000) after removal at each pair of error rates")
    out["pairs"] = {}
    for risks, condition in TRAINED_AT.items():
        s = rows(condition, "single", risks)
        r = out["pairs"][risks] = {c: per_arch(s, c) for c in PAIR_COLUMNS}
        r["locked"] = int(s.locked.sum())
        print(f"  {risks:10s} trained there           {text(r['dBrier0_A'], 2)}")
        if risks != WIDE:
            s = rows(REFERENCE, "transfer", risks)
            r["transfer"] = {c: per_arch(s, c) for c in TRANSFER_COLUMNS}
            print(f"  {risks:10s} trained at 0.035/0.36   {text(r['transfer']['dBrier0_A'], 2)}")

    (HERE / "summary.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
