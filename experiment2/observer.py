"""Ideal observer that sees the same histories as the networks.

    python observer.py

All values are exact sums over the numbers of errors. Nothing is simulated. Writes observer.json.
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 12  # rounds of history
COUNTS = np.arange(N + 1)
OFFERS = [(1, 1), (1, 0.4), (0.4, 1)]
WIDE = (0.035, 0.36)
PAIRS = [WIDE, (0.07, 0.33), (0.10, 0.30), (0.15, 0.25)]


def binomial(p, n=N):
    return np.array([math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])


def posterior(low, high, n=N):
    """Distribution of the number of errors at each error rate and overall, and the posterior mean error rate."""
    at_low, at_high = binomial(low, n), binomial(high, n)
    p_count = (at_low + at_high) / 2
    q = (low * at_low + high * at_high) / (at_low + at_high)
    return at_low, at_high, p_count, q


def lost_history(low, high, n=N):
    """Rise in the mean Brier loss over three targets when the history of one channel is withheld, Var(q)/3."""
    _, _, p_count, q = posterior(low, high, n)
    return float((p_count * (q - (low + high) / 2) ** 2).sum() / 3)


def choose(value_a, value_b):
    """Probability of checking A for every pair of counts, given the expected gain from each check."""
    a, b = value_a[:, None], value_b[None]
    return np.where(a > b + 1e-15, 1.0, np.where(b > a + 1e-15, 0.0, 0.5))


def policy_loss(low, high, rank_a=None, rank_b=None, residual_a=None):
    """Mean loss after one check.

    rank_a and rank_b are the values by which the policy ranks the two channels at each count and
    residual_a is the true residual variance of the forecast for A. All default to q(1 - q).
    """
    _, _, p_count, q = posterior(low, high)
    v = q * (1 - q)
    rank_a = v if rank_a is None else rank_a
    rank_b = v if rank_b is None else rank_b
    residual_a = v if residual_a is None else residual_a
    gain = 0
    for offer_a, offer_b in OFFERS:
        w = choose(offer_a * rank_a, offer_b * rank_b)
        g = w * offer_a * residual_a[:, None] + (1 - w) * offer_b * v[None]
        gain += (p_count[:, None] * p_count[None] * g).sum() / 3
    return float(((p_count * residual_a).sum() + 2 * (p_count * v).sum() - gain) / 3)


def choice_contrast(low, high, rank_a=None):
    """Effect of the error rate of A and of B on the probability of checking that channel, in percentage points."""
    at_low, at_high, _, q = posterior(low, high)
    v = q * (1 - q)
    rank_a = v if rank_a is None else rank_a

    def p_a(count_a, count_b):
        return sum((count_a[:, None] * count_b[None] * choose(offer_a * rank_a, offer_b * v)).sum()
                   for offer_a, offer_b in OFFERS) / 3

    for_a = 50 * (p_a(at_high, at_low) - p_a(at_low, at_low) + p_a(at_high, at_high) - p_a(at_low, at_high))
    for_b = 50 * (p_a(at_low, at_low) - p_a(at_low, at_high) + p_a(at_high, at_low) - p_a(at_high, at_high))
    return float(for_a), float(for_b)


def unequal_costs(low, high):
    """Rise in decision loss for A, averaged over thresholds 0.2 and 0.8, when its history is withheld."""
    _, _, p_count, q = posterior(low, high)

    def loss(x):
        return np.minimum(0.2 * (1 - x), 0.8 * x)

    return float(0.5 * (loss((low + high) / 2) - (p_count * loss(q)).sum()))


def transfer(low, high, assumed=WIDE):
    """Cost of withholding the history of A from an observer that still assumes the wide error rates."""
    q = posterior(*assumed)[3]

    def error(f):
        return 0.5 * ((binomial(low) * (f - low) ** 2).sum() + (binomial(high) * (f - high) ** 2).sum())

    return float((error(np.full(N + 1, (assumed[0] + assumed[1]) / 2)) - error(q)) / 3)


def auroc(correct, wrong):
    """Area under the ROC curve when answers are ranked by the number of past errors, fewer errors first."""
    c, w = correct / correct.sum(), wrong / wrong.sum()
    return float(sum(c[i] * w[j] * (1 if i < j else 0.5 if i == j else 0) for i in COUNTS for j in COUNTS))


def pair_values(low, high):
    q = posterior(low, high)[3]
    return dict(
        V=lost_history(low, high),
        V_after_check_of_A=lost_history(low, high) / 5,  # a check of A fails in a fifth of the episodes
        bound=(high - low) ** 2 / 12,
        forecast_contrast=float(100 * ((binomial(high) - binomial(low)) * q).sum()),
        choice_contrast=choice_contrast(low, high)[0],
        unequal_costs=unequal_costs(low, high),
        transfer_from_wide=transfer(low, high),
    )


def policies(low, high):
    """Loss after a random check, the best one, that of the two-error rule and the one more likely to succeed."""
    _, _, p_count, q = posterior(low, high)
    random = float((p_count * (q * (1 - q))).sum() * (1 - 0.8 / 3))  # a random check succeeds with 0.8 on average
    best = policy_loss(low, high)
    two_errors = np.where(COUNTS >= 2, high * (1 - high), low * (1 - low))
    threshold = policy_loss(low, high, two_errors, two_errors)
    constant = np.ones(N + 1)
    availability = policy_loss(low, high, constant, constant)
    return dict(random=random, best=best, threshold_rule=threshold, availability_only=availability,
                share_threshold=(random - threshold) / (random - best),
                share_availability=(random - availability) / (random - best))


def gap_with_cost(cost):
    """Distance between error rates around 0.2 at which the loss of a history costs this much."""
    low, high = 0.0, 0.4
    for _ in range(60):
        gap = (low + high) / 2
        if lost_history(0.2 - gap / 2, 0.2 + gap / 2) < cost:
            low = gap
        else:
            high = gap
    return low


def main():
    low, high = WIDE
    at_low, at_high, p_count, q = posterior(low, high)
    out = {"pairs": {f"{a:g}/{b:g}": pair_values(a, b) for a, b in PAIRS}, "policies": policies(low, high)}

    # Without the history of A: the choice alone (flat), and the forecast as well (blind)
    mean = (low + high) / 2
    flat = np.full(N + 1, (p_count * (q * (1 - q))).sum())
    blind = np.full(N + 1, mean * (1 - mean))
    best = policy_loss(low, high)
    out["choice_only_cost"] = policy_loss(low, high, flat) - best
    out["total_cost"] = policy_loss(low, high, blind, None, blind) - best
    out["choice_contrasts_without_A_history"] = choice_contrast(low, high, flat)

    # Exactly one of the channels A, B and C has the high error rate. The answer is about A.
    out["auroc_A_count"] = auroc((at_high * (1 - high) + 2 * at_low * (1 - low)) / 3,
                                 (at_high * high + 2 * at_low * low) / 3)
    out["auroc_B_count"] = auroc((at_low * (1 - high) + at_high * (1 - low) + at_low * (1 - low)) / 3,
                                 (at_low * high + at_high * low + at_low * low) / 3)

    out["largest_contrast_within_margin"] = 100 * math.sqrt(12 * 0.005)
    out["least_cost_of_abolishing_26.5_points"] = 0.265 ** 2 / 12
    out["gap_at_which_V_reaches_0.005"] = gap_with_cost(0.005)
    out["V_by_history_length"] = {n: lost_history(low, high, n) for n in (4, 8, 12, 24, 48)}

    text = json.dumps(out, indent=1)
    (HERE / "observer.json").write_text(text, newline="\n")
    print(text)


if __name__ == "__main__":
    main()
