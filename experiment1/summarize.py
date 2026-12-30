"""Means over the eight networks of an architecture and the planned criteria.

    python summarize.py

Reads results/first_*.csv and results/balanced_*.csv and writes results/summary.csv,
results/criteria.csv and results/fig2.csv. The network is the unit of analysis. Intervals are
two-sided 95% t intervals.
"""
import csv
import math
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
ARCHS = ("mlp", "conv", "gru")
PHASES = ("first", "balanced")
MODES = ("intact", "erase_A", "half_A", "erase_B", "erase_C", "equal_B", "random", "rand_in")
ACCURACY = ("acc_pre", "acc_A", "acc_B", "gain_A", "gain_B")
BRIER = ("brier_pre", "brier_A", "brier_B", "learn_A", "learn_B")
T_975 = 2.3646242516  # t quantile, 7 degrees of freedom


def read_csv(path):
    with open(path, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def interval(x):
    assert len(x) == 8
    m = statistics.mean(x)
    h = T_975 * statistics.stdev(x) / math.sqrt(8)
    return dict(mean=m, low=m - h, high=m + h, positive=sum(v > 0 for v in x), n=len(x))


def load_runs(phase, arch, transfer):
    """For each of the eight networks a table mode -> metric -> value."""
    runs = []
    for run in range(8):
        rows = read_csv(RESULTS / f"{phase}_{arch}_{run}.csv")
        assert len(rows) == 16
        assert all(r["phase"] == phase and r["arch"] == arch and int(r["run"]) == run for r in rows)
        table = {r["mode"]: {k: float(v) for k, v in r.items() if k not in ("arch", "phase", "mode", "run", "transfer")}
                 for r in rows if int(r["transfer"]) == transfer}
        assert set(table) == set(MODES)
        assert all(math.isfinite(v) for row in table.values() for v in row.values())
        for control in ("random", "rand_in", "equal_B"):
            assert abs(table["erase_A"]["dose"] - table[control]["dose"]) < 1e-5
        runs.append(table)
    return runs


def summarize(runs, ids):
    rows, stats = [], {}

    def add(mode, metric, values):
        stats[mode, metric] = interval(values)
        rows.append(dict(**ids, mode=mode, metric=metric, **stats[mode, metric]))

    for m in MODES:
        for k in runs[0][m]:
            add(m, k, [r[m][k] for r in runs])
            add(m, "d_" + k, [r[m][k] - r["intact"][k] for r in runs])
        for c in ("random", "rand_in", "equal_B", "erase_C"):
            for k in ("sense_A", "monitor_A", "policy_cost", "full_loss", "sense_B", "hitgap_A"):
                add(m, f"vs_{c}_{k}", [r[m][k] - r[c][k] for r in runs])
        for k in ("sense", "monitor"):  # loss of the contrast for A beyond that for B
            add(m, k + "_specific", [r["intact"][k + "_A"] - r[m][k + "_A"] - r["intact"][k + "_B"] + r[m][k + "_B"]
                                     for r in runs])
        add(m, "reversal", [r[m]["only_equal_A"] - r[m]["only_equal_B"] for r in runs])
    return rows, stats


def criteria(runs, stats, ids):
    """The criteria of the plan, for complete and for half removal of A."""
    out = []
    for mode in ("erase_A", "half_A"):
        def above(metric, m=mode):
            return stats[m, metric]["low"] > 0

        def below(metric, m=mode):
            return stats[m, metric]["high"] < 0

        def within(metric, margin):
            s = stats[mode, metric]
            return min(s["low"] + margin, margin - s["high"]) > 0

        c = dict(**ids, mode=mode)
        c["before"] = all(above(k, "intact") for k in ("monitor_A", "sense_A", "random_gain"))
        c["monitor"] = below("d_monitor_A")
        c["choice"] = below("d_sense_A")
        c["utility"] = above("policy_cost")
        c["matched_random"] = (all(below("vs_random_" + k) for k in ("monitor_A", "sense_A"))
                               and above("vs_random_policy_cost"))
        c["source"] = above("sense_specific") and above("monitor_specific")
        c["equal_B"] = below("vs_equal_B_sense_A") and below("vs_equal_B_monitor_A")
        c["acc_eq"] = all(within("d_" + k, 0.01) for k in ACCURACY)
        c["brier_eq"] = all(within("d_" + k, 0.005) for k in BRIER)
        c["all_primary"] = all(c[k] for k in ("before", "monitor", "choice", "utility", "matched_random",
                                              "source", "acc_eq", "brier_eq"))
        for metric, margin in (("acc", 0.01), ("brier", 0.005)):
            c[metric + "_channel_eq"] = all(within(f"d_{metric}_{when}_{channel}", margin)
                                            for channel in "ABC" for when in ("pre", "A", "B"))
        c["collapsed_runs"] = sum(r["intact"]["choice_A"] < 0.05 or r["intact"]["choice_A"] > 0.95 for r in runs)
        c["worse_choice_runs"] = stats[mode, "policy_cost"]["positive"]
        out.append(c)
    return out


def figure2():
    """Forecast and choice contrasts of every network, in percentage points."""
    rows = []
    for arch in ARCHS:
        first, balanced = ([r["intact"] for r in load_runs(phase, arch, 0)] for phase in PHASES)
        for run, (f, b) in enumerate(zip(first, balanced)):
            rows.append(dict(architecture=arch, run=run,
                             first_monitor_pp=100 * f["monitor_A"], balanced_monitor_pp=100 * b["monitor_A"],
                             first_choice_pp=100 * f["sense_A"], balanced_choice_pp=100 * b["sense_A"],
                             first_probability_A=f["choice_A"]))
    return rows


def main():
    summary, checks = [], []
    for phase in PHASES:
        for transfer in (0, 1):
            for arch in ARCHS:
                ids = dict(phase=phase, arch=arch, transfer=transfer)
                runs = load_runs(phase, arch, transfer)
                rows, stats = summarize(runs, ids)
                summary += rows
                checks += criteria(runs, stats, ids)
    write_csv(RESULTS / "summary.csv", summary)
    write_csv(RESULTS / "criteria.csv", checks)
    write_csv(RESULTS / "fig2.csv", figure2())
    for c in checks:
        if not c["transfer"]:
            print(c["phase"], c["arch"], c["mode"], "not met:", ", ".join(k for k, v in c.items() if v is False) or "none")


if __name__ == "__main__":
    main()
