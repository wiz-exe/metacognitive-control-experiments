"""The removal of A repeated in new episodes, with a random control for the half dose as well.

    python retest.py

Same continued networks and directions, 6,144 choice episodes and 6,144 episodes with imposed
checks per pair of error rates. Writes results/retest.csv and results/retest_summary.csv.
"""
from evaluate import *
from summarize import interval


@torch.no_grad()
def retest(arch, run):
    net = load(arch, run, "balanced")
    center, u = directions(net, 357000 + 23 * run)
    out = []
    for transfer in (0, 1):
        rows = {}
        for part in ("choice", "forecast"):
            torch.manual_seed(394000 + run * 10 + 2 * transfer + (part == "forecast"))
            ep = generate(6144, True, risks=SHIFTED_RISKS if transfer else RISKS)
            code = net.encode(ep.history)
            a = ((code - center) @ u[0])[:, None]
            shift = a * u[0]
            noise = a.abs() * nn.functional.normalize(torch.randn_like(code), dim=1)
            assert torch.allclose(shift.norm(dim=1), noise.norm(dim=1), atol=2e-6)
            for mode, z in (("intact", code), ("erase_A", code - shift), ("random", code - noise),
                            ("half_A", code - shift * 0.5), ("half_random", code - noise * 0.5)):
                if part == "forecast":
                    rows[mode].update(forecast_metrics(net, z, ep))
                    continue
                p = net.select(z, ep.offer).sigmoid()
                if mode == "intact":
                    p_intact = p
                    initial = net.forecast(code, ep)
                    change = [((net.revised(code, ep, k) - ep.target).square()
                               - (initial - ep.target).square()).mean(1) * ep.offer[:, k] for k in (0, 1)]
                rows[mode] = dict(arch=arch, run=run, transfer=transfer, mode=mode,
                                  sense_A=contrast(p, ep.high[:, 0]), sense_B=-contrast(p, ep.high[:, 1]),
                                  policy_cost=avg((p - p_intact) * (change[0] - change[1])))
        out.extend(rows.values())
    return out


if __name__ == "__main__":
    table, summary = [], []
    for arch in ARCHS:
        runs = [retest(arch, run) for run in range(RUNS)]
        for rows in runs:
            table.extend(rows)
        for transfer in (0, 1):
            by_mode = [{r["mode"]: r for r in rows if r["transfer"] == transfer} for rows in runs]
            for mode, control in (("erase_A", "random"), ("half_A", "half_random")):
                for k in by_mode[0]["intact"]:
                    if k in ("arch", "run", "mode", "transfer"):
                        continue
                    for c in ("intact", control):
                        summary.append(dict(arch=arch, transfer=transfer, mode=mode, control=c, metric=k,
                                            **interval([r[mode][k] - r[c][k] for r in by_mode])))
        print(arch, "done", flush=True)
    write_csv(RESULTS / "retest.csv", table)
    write_csv(RESULTS / "retest_summary.csv", summary)
