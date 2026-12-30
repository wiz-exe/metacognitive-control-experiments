"""Means, intervals and counts of Experiment 3 and of the additional analyses of Experiment 2.

    python summarize.py

Reads lock_in.csv, followup_*.csv, extra_*.csv and ../experiment2/per_network.csv and writes
summary.json. Lists of five numbers hold the mean, the limits of the 95% t interval, the minimum and
the maximum. Those under bonferroni hold the mean and the corrected limits, exact holds the limits of
the exact 95% interval in percent. Losses are multiplied by 1,000.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ARCHS = ("MLP", "CNN", "GRU")
CELLS = ("self_self", "self_random", "random_self", "random_random")
MAIN_CONDITIONS = ("self_joint", "self_predonly", "random_joint", "random_predonly")
MEASURES = ("counts", "order", "history")
THRESHOLDS = (0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99)
N_COMPARISONS = 24  # planned comparisons of Experiment 2


def interval(x, level=0.95):
    x = np.asarray(x, float)
    mean = x.mean()
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return [float(v) for v in (mean, mean - h, mean + h, x.min(), x.max())]


def clopper_pearson(k, n):
    """Exact 95% interval in percent."""
    low = 100 * float(stats.beta.ppf(0.025, k, n - k + 1)) if k else 0.0
    high = 100 * float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 100.0
    return [low, high]


def read(pattern, n_networks):
    """Join the files of all processes. A file left over from another split would count networks twice."""
    d = pd.concat([pd.read_csv(f) for f in sorted(HERE.glob(pattern))], ignore_index=True)
    names = [c for c in ("cell", "what", "arch", "network") if c in d]
    if len(d) != n_networks or d.duplicated(names).any():
        sys.exit(f"{pattern} has {len(d)} rows instead of one for each of {n_networks} networks. "
                 "A file is missing or was left over from another split.")
    return d


def by_arch(d, column):
    return {arch: interval(d[d.arch == arch][column]) for arch in ARCHS}


def is_locked(d, threshold=0.95):
    return np.maximum(d.mean_pi, 1 - d.mean_pi) > threshold


def lock_in(d):
    locked, prefers_a = is_locked(d), d.mean_pi > 0.5
    inside, outside = d[locked], d[~locked]
    n = int(locked.sum())
    out = dict(
        locked=[int(locked[d.arch == arch].sum()) for arch in ARCHS],
        total=n,
        n=len(d),
        exact=clopper_pearson(n, len(d)),
        thresholds={f"{t:g}": int(is_locked(d, t).sum()) for t in THRESHOLDS},
        prefer_A=int((locked & prefers_a).sum()),
        forecast_locked=float(inside.forecast.mean()) if n else None,
        forecast_others=float(outside.forecast.mean()),
        choice_others=[float(outside.choiceA.min()), float(outside.choiceA.max())],
    )
    if n > 1:  # value of a successful check of the preferred and of the other channel
        a = inside.mean_pi > 0.5
        out["gain_preferred"] = interval(np.where(a, inside.validA, inside.validB))
        out["gain_other"] = interval(np.where(a, inside.validB, inside.validA))
    return out


def experiment3():
    d = read("lock_in.csv", 288)
    out = {cell: lock_in(d[d.cell == cell]) for cell in CELLS}
    # Networks that lock in with both rules for the selector, and those that then prefer the same channel
    wide = d.assign(locked=is_locked(d), prefers_a=d.mean_pi > 0.5).pivot(
        index=["arch", "network"], columns="cell", values=["locked", "prefers_a"])
    both = wide["locked"]["self_self"].astype(bool) & wide["locked"]["self_random"].astype(bool)
    same = wide["prefers_a"]["self_self"] == wide["prefers_a"]["self_random"]
    out["locked_in_both"] = [int(both.sum()), int((both & same).sum())]
    return out


def followup():
    d = read("followup_*.csv", 72).sort_values(["arch", "network"]).reset_index(drop=True)
    d["bound_margin"] = d.first_cost - d.info_used
    d["bound_margin_complete"] = d.complete_cost - d.info_used
    d["aimed_share"] = 100 * (1 - d.pinned_choice / d.choice)
    d["random_share"] = 100 * (1 - d.pinned_random_choice / d.choice)
    d["var_calibrated"] = 1e3 * d.var_forecast / 3
    for m in MEASURES:
        d["difference_" + m] = d["cov_" + m] - d["composite_cov_" + m]

    columns = [c for c in d if c not in ("arch", "network")]
    covariation = [c for c in columns if c.startswith(("composite_cov", "difference"))]
    even = d[d.network % 2 == 0]  # composites 0+1, 2+3, ... have no network in common
    return dict(
        networks={c: by_arch(d, c) for c in columns},
        n_networks=len(d),
        disjoint_composites={c: by_arch(even, c) for c in covariation},
        positive_differences={m: int((d["difference_" + m] > 0).sum()) for m in MEASURES},
    )


def longer_training():
    d = read("extra_*.csv", 26)
    weak, long = d[d.what == "weak"], d[d.what == "long"]
    return dict(
        weak_networks=weak.drop(columns="what").to_dict("records"),
        long_training={c: by_arch(long, c) for c in ("forecast", "forecast_A", "choiceA", "dBrier0_A", "dAcc0_A")},
    )


def experiment2_additions():
    """Other thresholds for lock-in, composites without a common network, and a Bonferroni correction."""
    d = pd.read_csv(HERE.parent / "experiment2" / "per_network.csv")
    single = d[d.kind == "single"]

    def reference(kind, arch):
        s = d[(d.condition == "random_predonly") & (d.kind == kind) & (d.arch == arch)]
        return s.sort_values("network").reset_index(drop=True)

    def difference(arch):
        return reference("single", arch).covariation - reference("composite", arch).covariation

    def two_halves(x):  # networks 0+1, 2+3, ... and 1+2, 3+4, ...
        return [interval(x[start::2]) for start in (0, 1)]

    disjoint = {c: {arch: two_halves(reference("composite", arch)[c]) for arch in ARCHS}
                for c in ("forecast_A", "choiceA_A", "dBrier0_A", "choice_cost_A", "covariation")}
    disjoint["covariation_difference"] = {arch: two_halves(difference(arch)) for arch in ARCHS}

    level = 1 - 0.05 / N_COMPARISONS
    corrected = dict(
        choice={arch: interval(reference("single", arch).choiceA, level)[:3] for arch in ARCHS},
        covariation={arch: interval(difference(arch), level)[:3] for arch in ARCHS},
        brier={},
        accuracy={},
    )
    for condition, risks in (("random_predonly", "0.035/0.36"), ("random_predonly_07_33", "0.07/0.33"),
                             ("random_predonly_10_30", "0.1/0.3"), ("random_predonly_15_25", "0.15/0.25")):
        for arch in ARCHS:
            s = single[(single.condition == condition) & (single.arch == arch)]
            corrected["accuracy"][f"{risks} {arch}"] = interval(s.dAcc0_A, level)[:3]
            if risks in ("0.1/0.3", "0.15/0.25"):
                corrected["brier"][f"{risks} {arch}"] = interval(s.dBrier0_A, level)[:3]

    def above_zero(name):
        return all(low > 0 for _, low, _ in corrected[name].values())

    def within(name, margin):
        return all(-margin < low and high < margin for _, low, high in corrected[name].values())

    return dict(
        experiment2_lock_in={c: lock_in(single[single.condition == c]) for c in MAIN_CONDITIONS},
        experiment2_disjoint=disjoint,
        bonferroni=corrected,
        bonferroni_all_hold=(above_zero("choice") and above_zero("covariation")
                             and within("brier", 5) and within("accuracy", 1)),
    )


def main():
    out = {"experiment3": experiment3(), **followup(), **longer_training(), **experiment2_additions()}
    (HERE / "summary.json").write_text(json.dumps(out, indent=1), newline="\n")

    print("Networks locked in (MLP, CNN, GRU), predictor's and selector's checks:")
    for cell in CELLS:
        r = out["experiment3"][cell]
        print(f"  {cell:14s} {r['locked']} = {r['total']}/{r['n']}")
    print("Follow-up analyses, means over 24 networks (MLP, CNN, GRU):")
    for c in ("info_used", "first_cost", "second_cost", "complete_cost", "nonlinear_z1", "nonlinear_z3",
              "cov_history", "composite_cov_history", "aimed_share"):
        print(f"  {c:22s}", *(f"{out['networks'][c][arch][0]:8.3f}" for arch in ARCHS))
    print("Bonferroni-corrected criteria of Experiment 2 all hold:", out["bonferroni_all_hold"])


if __name__ == "__main__":
    main()
