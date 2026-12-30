"""One table of the 816 networks of the three experiments and one of their 12 conditions.

    python make_tables.py

Reads the result tables of the three experiments and writes networks.csv and conditions.csv. The
columns are described in README.md. Needs only the standard library.
"""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARCHS = ("MLP", "CNN", "GRU")
CONDITIONS = ("initial",
              "self_joint", "self_predonly", "random_joint", "random_predonly",
              "random_predonly_07_33", "random_predonly_10_30", "random_predonly_15_25",
              "self_self", "self_random", "random_self", "random_random")
WIDE = "0.035/0.36"


def read(path):
    with open(ROOT / path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with open(ROOT / path, "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def network(experiment, condition, arch, run, risks, p_a, forecast, choice, brier, table, weights,
            later_table="", later_weights=""):
    for path in (table, weights, later_table, later_weights):
        assert (ROOT / path).exists(), path
    low, high = risks.split("/")
    return dict(experiment=experiment, condition=condition, architecture=arch, run=int(run),
                risk_low=low, risk_high=high, mean_p_check_A=p_a,
                locked_in=int(float(p_a) > 0.95 or float(p_a) < 0.05),
                forecast_A_pp=forecast, choice_A_pp=choice, initial_brier=brier,
                source_csv=table, weights_npz=weights,
                continuation_csv=later_table, continuation_npz=later_weights)


def experiment1():
    results, weights = "experiment1/results/", "experiment1/weights/"
    for r in read(results + "fig2.csv"):
        name = f"{r['architecture']}_{r['run']}"
        table = f"{results}first_{name}.csv"
        intact = next(t for t in read(table) if t["mode"] == "intact" and t["transfer"] == "0")
        yield network(1, "initial", dict(mlp="MLP", conv="CNN", gru="GRU")[r["architecture"]], r["run"], WIDE,
                      r["first_probability_A"], r["first_monitor_pp"], r["first_choice_pp"], intact["brier_pre"],
                      table, f"{weights}{name}.npz",
                      f"{results}balanced_{name}.csv", f"{weights}balanced_{name}.npz")


def experiments2_and_3():
    for experiment, table, column in ((2, "experiment2/per_network.csv", "condition"),
                                      (3, "experiment3/lock_in.csv", "cell")):
        for r in read(table):
            if r.get("kind", "single") != "single":
                continue
            weights = f"experiment{experiment}/params/{r[column]}__{r['arch']}__{int(r['network']):02d}.npz"
            yield network(experiment, r[column], r["arch"], r["network"], r.get("test_risks", WIDE),
                          r["mean_pi"], r["forecast"], r["choiceA"], r["brier0"], table, weights)


def summarize(rows):
    def average(column):
        return round(mean(float(r[column]) for r in rows), 8)

    locked = {arch: sum(r["locked_in"] for r in rows if r["architecture"] == arch) for arch in ARCHS}
    total = sum(locked.values())
    return dict({k: rows[0][k] for k in ("experiment", "condition", "risk_low", "risk_high")},
                networks=len(rows), locked_in=total, **{"locked_" + arch: n for arch, n in locked.items()},
                locked_percent=round(100 * total / len(rows), 6),
                mean_forecast_A_pp=average("forecast_A_pp"), mean_choice_A_pp=average("choice_A_pp"))


def main():
    networks = [*experiment1(), *experiments2_and_3()]
    networks.sort(key=lambda r: (CONDITIONS.index(r["condition"]), ARCHS.index(r["architecture"]), r["run"]))
    conditions = [summarize([r for r in networks if r["condition"] == c]) for c in CONDITIONS]
    write("networks.csv", networks)
    write("conditions.csv", conditions)
    for r in conditions:
        print(f"Experiment {r['experiment']}  {r['condition']:22s} {r['locked_in']:2d} of {r['networks']} networks locked in")


if __name__ == "__main__":
    main()
