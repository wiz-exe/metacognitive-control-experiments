"""Ideal observer and simpler rules for choosing a check, by enumeration.

    python observer.py

For an observer that sees only reads and targets, the number of errors in each channel is all
that matters. The script runs through the 8 patterns of error rates, the 13^3 triples of error
counts and the three offers, each weighted by its probability in the design. Nothing is sampled.
Writes results/observer.csv with one row per group of episodes, offer and rule.

Rules: random; always_A; always_B; validity (the check more likely to succeed); higher_count;
A_ge_2 (check A after two or more errors in A); threshold_2 and threshold_3 (a channel counts as
unreliable after at least two or three errors); public_bayes (the ideal observer); public_blind_A (the
same without the history of A); hidden_oracle (knows the error rates).

group    all episodes; one_high (one channel has the high error rate); A_only, B_only, C_only (that
         channel alone); A_or_B_only (A alone or B alone); AB_different and AB_same (error rates of
         A and B); A_high, A_low and so on; cell_100 and so on (pattern for A, B and C, 1 = high)
profile  the offer, or pooled for the mean over the three offers
policy   the rule

Columns, with Brier losses averaged over the three targets:
  p_A                      probability of checking A
  pre, brier, gain         loss before the check, loss after it, and the difference
  excess_public            brier minus that of the ideal observer
  public_score             gain that the ideal observer expects from the choice
  rate_value, rate_regret  value of the choice given the true error rates, and how far it is below the best
  conf_A                   probability assigned to the read of A
  forced_A, forced_B       loss when a check of A or of B is imposed
  acc_pre, acc_after_A, acc_after_B   accuracy without a check and with each check imposed
  choice_component         loss added if only the choices deviate from those of the ideal observer
"""
import csv
import os
from itertools import product
from math import comb
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the last digits depend on the number of threads

import numpy as np

ROUNDS = 12
RATES = np.array([7, 72]) / 200  # 0.035 and 0.36
OFFERS = {"both": (1.0, 1.0), "favor_A": (1.0, 0.4), "favor_B": (0.4, 1.0)}

# Probability of k errors at each error rate, and the posterior mean error rate after k errors
PMF = np.array([[comb(ROUNDS, k) * u**k * (200 - u) ** (ROUNDS - k) / 200**ROUNDS for k in range(ROUNDS + 1)]
                for u in (7, 72)])
Q = (RATES @ PMF) / PMF.sum(axis=0)


def var(p):
    return p * (1 - p)


def choose(a, b):
    """1 where a is larger, 0 where b is larger, 1/2 for ties."""
    return (a > b) + 0.5 * (a == b)


def rules(errors, q, p, offer):
    """Probability of checking A under each rule."""
    def best(value):
        return choose(value[0] * offer[0], value[1] * offer[1])

    def threshold(n):
        return best(var(RATES[(errors >= n).astype(int)]))

    return {
        "random": np.full(errors[0].shape, 0.5),
        "always_A": np.ones(errors[0].shape),
        "always_B": np.zeros(errors[0].shape),
        "validity": best(np.ones_like(errors)),
        "higher_count": choose(errors[0], errors[1]),
        "A_ge_2": (errors[0] >= 2).astype(float),
        "threshold_2": threshold(2),
        "threshold_3": threshold(3),
        "public_bayes": best(var(q)),
        "public_blind_A": choose(offer[0] * var(RATES.mean()), offer[1] * var(q[1])),
        "hidden_oracle": best(var(p)),
    }


def groups(high):
    """Masks for the groups of episodes, from the pattern of high error rates."""
    out = {
        "all": np.ones(high.shape[1], dtype=bool),
        "one_high": high.sum(axis=0) == 1,
        "A_or_B_only": (high[0] != high[1]) & (high[2] == 0),
        "AB_different": high[0] != high[1],
        "AB_same": high[0] == high[1],
    }
    for j, name in enumerate("ABC"):
        out[name + "_only"] = out["one_high"] & (high[j] == 1)
        out[name + "_high"] = high[j] == 1
        out[name + "_low"] = high[j] == 0
    for pattern in product((0, 1), repeat=3):
        out["cell_" + "".join(map(str, pattern))] = (high == np.array(pattern)[:, None]).all(axis=0)
    return out


def main():
    patterns = np.array(list(product((0, 1), repeat=3)))
    counts = np.indices((ROUNDS + 1,) * 3).reshape(3, -1)
    errors = np.tile(counts, len(patterns))
    high = np.repeat(patterns.T, counts.shape[1], axis=1)
    p, q = RATES[high], Q[errors]
    weight = PMF[high, errors].prod(axis=0) / len(patterns)
    np.testing.assert_allclose(weight.sum(), 1, atol=1e-13)

    masks = groups(high)
    weights = np.stack([weight * mask for mask in masks.values()])
    weights /= weights.sum(axis=1, keepdims=True)

    loss = p * (1 - q) ** 2 + (1 - p) * q**2  # of the ideal forecast, given the true error rate
    acc = 1 - p.mean(axis=0)
    table = {}
    for offer_name, f in OFFERS.items():
        choices = rules(errors, q, p, f)
        ideal = choices["public_bayes"]
        gain_a, gain_b = f[0] * loss[0] / 3, f[1] * loss[1] / 3
        rate_a, rate_b = f[0] * var(p[0]) / 3, f[1] * var(p[1]) / 3
        expected_a, expected_b = f[0] * var(q[0]) / 3, f[1] * var(q[1]) / 3
        final_ideal = loss.mean(axis=0) - (ideal * gain_a + (1 - ideal) * gain_b)
        for rule, w in choices.items():
            forecast = p if rule == "hidden_oracle" else q
            if rule == "public_blind_A":
                forecast = q.copy()
                forecast[0] = RATES.mean()
            own_loss = p * (1 - forecast) ** 2 + (1 - p) * forecast**2
            pre = own_loss.mean(axis=0)
            own_a, own_b = f[0] * own_loss[0] / 3, f[1] * own_loss[1] / 3
            gain = w * own_a + (1 - w) * own_b
            value = w * rate_a + (1 - w) * rate_b
            columns = dict(
                p_A=w, pre=pre, brier=pre - gain, excess_public=pre - gain - final_ideal, gain=gain,
                public_score=w * expected_a + (1 - w) * expected_b,
                rate_value=value, rate_regret=np.maximum(rate_a, rate_b) - value,
                conf_A=1 - forecast[0], forced_A=pre - own_a, forced_B=pre - own_b,
                acc_pre=acc, acc_after_A=acc + f[0] * p[0] / 3, acc_after_B=acc + f[1] * p[1] / 3,
                choice_component=(ideal - w) * (gain_a - gain_b))
            means = weights @ np.stack(list(columns.values())).T
            for group, row in zip(masks, means):
                table[group, offer_name, rule] = dict(zip(columns, row))

    for group in masks:
        for rule in choices:
            rows = [table[group, offer_name, rule] for offer_name in OFFERS]
            table[group, "pooled", rule] = {k: np.mean([r[k] for r in rows]) for k in columns}

    path = Path(__file__).resolve().parent / "results" / "observer.csv"
    with open(path, "w", newline="", encoding="utf8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["group", "profile", "policy", *columns])
        for key, row in table.items():
            out.writerow([*key, *(format(v, ".14g") for v in row.values())])

    for rule in ("public_bayes", "public_blind_A", "threshold_2"):
        hi, lo = table["A_high", "pooled", rule], table["A_low", "pooled", rule]
        print(f"{rule:15s} choice contrast {100 * (hi['p_A'] - lo['p_A']):6.2f}   "
              f"forecast contrast {100 * (lo['conf_A'] - hi['conf_A']):6.2f}   "
              f"loss after the check {table['all', 'pooled', rule]['brier']:.5f}")


if __name__ == "__main__":
    main()
