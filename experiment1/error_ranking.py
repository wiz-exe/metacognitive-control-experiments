"""Ranking of right and wrong answers by the forecasts, and the choices of the networks against other rules.

    python error_ranking.py

Uses the trained networks, the test episodes of evaluate.py and triplets.py, and for a comparison the
tables results/first_*.csv and results/balanced_*.csv. Writes
  results/error_ranking.csv          AUROC for the initial forecast of A, one row per network and test set
  results/choice_rules.csv           loss after the check under other rules, with the network's own forecasts
  results/error_ranking_summary.csv  means with 95% t intervals over the eight networks
  results/error_ranking_exact.csv    exact AUROC of an observer that ranks answers by the number of errors
"""
import math
import statistics
from itertools import product

from summarize import read_csv
from triplets import *

T_975 = 2.3646242515927844  # 7 degrees of freedom, with more digits than in summarize.py


def auroc_within(confidence, correct, group):
    """AUROC over pairs from the same group."""
    total, n_pairs = 0, 0
    for g in group.unique():
        m = group == g
        pairs = int(correct[m].sum()) * int((~correct[m]).sum())
        if pairs:
            total += pairs * float(auroc(confidence[m], correct[m]))
            n_pairs += pairs
    return total / n_pairs


def error_counts(ep):
    return (ep.history[:, :, :3] != ep.history[:, :, 3:]).sum(1)


def ranking(net, ep):
    forecast = net.forecast(net.encode(ep.history), ep)[:, 0]
    confidence = torch.maximum(forecast, 1.0 - forecast)
    read, target = ep.read[:, 0] > 0, ep.target[:, 0].bool()
    correct = (forecast >= 0.5) == target
    k, high = error_counts(ep)[:, 0], ep.high[:, 0]
    pooled, by_count = auroc(confidence, correct), auroc(-k, correct)
    return dict(auc=pooled, count_for_network=by_count, net_minus_count=pooled - by_count,
                count_for_raw=auroc(-k, read == target),
                within_low=auroc(confidence[high == 0], correct[high == 0]),
                within_high=auroc(confidence[high == 1], correct[high == 1]),
                within_risk=auroc_within(confidence, correct, high),
                within_count=auroc_within(confidence, correct, k),
                within_count_raw_target=auroc_within(confidence, read == target, k),
                disagreement=avg((forecast >= 0.5) != read), acc=avg(correct))


def choice_rules(net, ep):
    """Loss after the check for the network's choices, random ones, the two-error rule and the ideal ones."""
    code = net.encode(ep.history)
    _, scores = imposed_scores(net, code, ep)
    loss_a, loss_b = (s[0].mean(1) for s in scores[1:])
    p = net.select(code, ep.offer).sigmoid()
    row = dict(net=avg(loss_b + p * (loss_a - loss_b)))
    k = error_counts(ep)[:, :2].double()
    low, high = RISKS
    log_odds = k * math.log(high / low) + (12.0 - k) * math.log((1 - high) / (1 - low))
    rates = dict(threshold=torch.where(k >= 2, high, low).double(), bayes=low + (high - low) * torch.sigmoid(log_odds))
    for rule in ("random", "threshold", "bayes"):
        w = 0.5
        if rule != "random":
            value = ep.offer.double() * rates[rule] * (1.0 - rates[rule])
            w = (value[:, 0] > value[:, 1]).double() + 0.5 * (value[:, 0] == value[:, 1]).double()
        row[rule] = avg(loss_b.double() + w * (loss_a.double() - loss_b.double()))
        row[rule + "_minus_net"] = row[rule] - row["net"]
    return row


def summarize_runs(tables):
    out = []
    for table in tables:
        for phase, arch, test in product(("first", "balanced"), ARCHS, ("matched", "factorial", "choice")):
            rows = [r for r in table if (r["phase"], r["arch"], r.get("test", "choice")) == (phase, arch, test)]
            for k in rows[0] if rows else ():
                if k in ("test", "phase", "run", "arch"):
                    continue
                x = [float(r[k]) for r in rows]
                m, h = statistics.mean(x), T_975 * statistics.stdev(x) / math.sqrt(len(x))
                out.append(dict(phase=phase, arch=arch, test=test, metric=k, mean=m, lo=m - h, hi=m + h,
                                n=len(x), pos=sum(v > 0 for v in x)))
    return out


def exact_ranking():
    """AUROC for answers to A ranked by minus the number of errors in A or in B, for an observer that
    always gives the read as its answer. Each group lists equally likely pairs of error rates (A, B)."""
    low, high = RISKS
    sets = dict(triplets=[(high, low), (low, high), (low, low)], full=list(product((low, high), repeat=2)),
                A_low_triplets=[(low, high), (low, low)], A_high_triplets=[(high, low)])

    def pmf(k, p):
        return math.comb(12, k) * p**k * (1 - p) ** (12 - k)

    out = []
    for name, rates in sets.items():
        row = dict(group=name)
        for channel, label in enumerate("AB"):
            right = [sum((1 - r[0]) * pmf(k, r[channel]) for r in rates) / len(rates) for k in range(13)]
            wrong = [sum(r[0] * pmf(k, r[channel]) for r in rates) / len(rates) for k in range(13)]
            wins = sum(a * b * ((i < j) + 0.5 * (i == j)) for i, a in enumerate(right) for j, b in enumerate(wrong))
            row.setdefault("accuracy", sum(right))
            row["auc_by_" + label] = wins / (sum(right) * sum(wrong))
        out.append(row)
    return out


@torch.no_grad()
def main():
    ranks, choices = [], []
    for phase, arch, run in product(("first", "balanced"), ARCHS, range(RUNS)):
        net = load(arch, run, phase)
        ids = dict(phase=phase, arch=arch, run=run)
        tested = read_csv(RESULTS / f"{phase}_{arch}_{run}.csv")[0]
        seed = 356000 + run * 23 + 1000 * (phase == "balanced")
        torch.manual_seed(seed + 1)
        choices.append({**ids, **choice_rules(net, generate(N, True))})
        assert abs(choices[-1]["net"] - float(tested["full_loss"])) < 1e-6
        torch.manual_seed(seed + 2)
        ranks.append({**ids, "test": "factorial", **ranking(net, generate(N, True))})
        if phase == "balanced":
            torch.manual_seed(387100 + run)
            ranks.append({**ids, "test": "matched", **ranking(net, matched(N_TRIPLETS))})
    write_csv(RESULTS / "error_ranking.csv", ranks)
    write_csv(RESULTS / "choice_rules.csv", choices)
    summary = summarize_runs((ranks, choices))
    write_csv(RESULTS / "error_ranking_summary.csv", summary)
    write_csv(RESULTS / "error_ranking_exact.csv", exact_ranking())
    for r in summary:
        if r["phase"] == "balanced" and r["metric"] in ("auc", "within_risk", "threshold_minus_net"):
            print(r["arch"], r["test"], r["metric"], f"{r['mean']:.5f} ({r['lo']:.5f} to {r['hi']:.5f})")


if __name__ == "__main__":
    main()
