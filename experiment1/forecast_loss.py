"""Loss of the initial forecast for A by error rate, before and after removal of A.

    python forecast_loss.py

Compares the forecasts of the continued networks with those of the ideal observer in the same
episodes. Writes results/forecast_loss.csv and results/forecast_loss_summary.csv.
"""
from evaluate import *
from summarize import interval

METRICS = ("risk0", "risk1", "estimated0", "estimated1", "empirical", "bayes", "excess")


@torch.no_grad()
def decompose(arch, run):
    net = load(arch, run, "balanced")
    seed = 357000 + run * 23
    center, u = directions(net, seed)
    out = []
    for transfer in (0, 1):
        torch.manual_seed(seed + 2 + 10 * transfer)
        low, high = SHIFTED_RISKS if transfer else RISKS
        ep = generate(N, True, risks=(low, high))
        code = net.encode(ep.history)
        shift = ((code - center) @ u[0])[:, None] * u[0]
        wrong = ((ep.read[:, 0] > 0) != ep.target[:, 0].bool()).float()

        # Posterior mean error rate of A given the number of errors in its history
        k = (ep.history[:, :, 0] != ep.history[:, :, 3]).sum(1).double()
        log_odds = k * np.log(high / low) + (ROUNDS - k) * np.log((1 - high) / (1 - low))
        q = low + (high - low) * log_odds.sigmoid()

        rows = []
        for z in (code, code - shift):
            p = 1.0 - trust(net.forecast(z, ep), ep)[:, 0]
            loss = (p - wrong).square()
            r = {}
            for j in (0, 1):
                group = ep.high[:, 0] == j
                r[f"risk{j}"] = avg(loss[group])
                r[f"estimated{j}"] = avg(p[group])
            r.update(empirical=avg(loss), bayes=avg(q * (1.0 - q)), excess=avg((p.double() - q).square()))
            rows.append(r)
        intact, removed = rows
        for k in intact:
            out.append(dict(arch=arch, run=run, transfer=transfer, metric=k,
                            intact=intact[k], ablated=removed[k], delta=removed[k] - intact[k]))
    return out


if __name__ == "__main__":
    table = [r for arch in ARCHS for run in range(RUNS) for r in decompose(arch, run)]
    write_csv(RESULTS / "forecast_loss.csv", table)
    summary = []
    for arch in ARCHS:
        for transfer in (0, 1):
            for metric in METRICS:
                rows = [r for r in table if (r["arch"], r["transfer"], r["metric"]) == (arch, transfer, metric)]
                summary.append(dict(arch=arch, transfer=transfer, metric=metric,
                                    intact=np.mean([r["intact"] for r in rows]),
                                    ablated=np.mean([r["ablated"] for r in rows]),
                                    **interval([r["delta"] for r in rows])))
    write_csv(RESULTS / "forecast_loss_summary.csv", summary)
