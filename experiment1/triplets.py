"""Matched triplets: exactly one channel has the high error rate, and it moves between A, B and C.

    python triplets.py

The three episodes of a triplet contain the same errors in different channels. Uses the continued
networks. Writes results/triplets_<arch>_<run>.csv and results/triplets_summary.csv.
"""
from evaluate import *
from summarize import interval, read_csv

N_TRIPLETS = 2048


def auroc(confidence, correct):
    """Probability that a correct answer gets the higher confidence. Ties count one half."""
    x, g = confidence.numpy(), correct.numpy()
    wrong, right = np.sort(x[~g]), x[g]
    assert len(right) and len(wrong)
    wins = np.searchsorted(wrong, right, side="left") + np.searchsorted(wrong, right, side="right")
    return np.mean(wins) / (2 * len(wrong))


def matched(n):
    """Episodes 0..n-1 have the high error rate in A, the next n in B, the last n in C."""
    a = generate(n, high=torch.tensor([[1.0, 0.0, 0.0]]).expand(n, -1))
    x2 = random_sign(n, 2)
    parts = []
    for order in ([0, 1, 2], [1, 0, 2], [2, 1, 0]):
        history = torch.cat([a.history[:, :, :3][:, :, order], a.history[:, :, 3:][:, :, order]], dim=2)
        read, target = a.read[:, order], a.target[:, order]
        s = read * (2 * target - 1)
        pair = torch.stack([x2, x2 * s[:, :2]], dim=2)
        parts.append(Episodes(history, read, target, pair, torch.ones(n, 2), a.flip, a.high[:, order], a.luck))
    ep = Episodes(*(torch.cat(t) for t in zip(*parts)))

    wrong = ((ep.read > 0) != ep.target.bool()).sum(1)
    errors = (ep.history[:, :, :3] != ep.history[:, :, 3:]).sum(2)
    for v in (wrong, errors):
        assert torch.equal(v[:n], v[n:2 * n]) and torch.equal(v[:n], v[2 * n:])
    return ep


@torch.no_grad()
def evaluate_triplets(arch, run):
    net = load(arch, run, "balanced")
    center, u = directions(net, 357000 + run * 23)
    torch.manual_seed(387100 + run)
    n = N_TRIPLETS
    ep = matched(n)
    code = net.encode(ep.history)
    versions = dict(interventions(code, center, u))
    half_random = (code + versions["random"]) * 0.5
    assert torch.allclose((code - versions["half_A"]).norm(dim=1),
                          (0.5 * (code - versions["random"])).norm(dim=1), atol=2e-6)

    rows = []
    for mode, z in (("intact", code), ("erase_A", versions["erase_A"]), ("half_A", versions["half_A"]),
                    ("half_random", half_random), ("erase_B", versions["erase_B"])):
        p = net.select(z, ep.offer).sigmoid()
        forecast = net.forecast(z, ep)
        correct = (forecast >= 0.5) == ep.target.bool()
        counts = correct.sum(1).reshape(3, n)
        if mode == "intact":
            same = (counts == counts[0]).all(0)  # triplets with equal initial accuracy
            loss_a = (net.revised(code, ep, 0) - ep.target).square().mean(1)
            loss_b = (net.revised(code, ep, 1) - ep.target).square().mean(1)
            p_intact = p
        p_a, p_b, p_c = p.reshape(3, n)
        f, y = forecast[:, 0], ep.target[:, 0]
        cost = 0
        for threshold in (0.2, 0.8):  # unequal costs of errors about A
            say = (f >= threshold).float()
            cost = cost + 0.5 * (threshold * (1 - y) * say + (1 - threshold) * y * (1.0 - say))
        rows.append(dict(
            arch=arch, run=run, mode=mode, match_fraction=avg(same),
            match_A=avg(p_a), match_B=avg(p_b), match_C=avg(p_c),
            match_gap=avg(p_a - p_b), restricted_gap=avg((p_a - p_b)[same]),
            pre_A=avg(counts[0].float() / 3), pre_B=avg(counts[1].float() / 3), pre_C=avg(counts[2].float() / 3),
            type2_A=auroc(torch.maximum(f, 1.0 - f), correct[:, 0]),
            type2_B=auroc(torch.maximum(forecast[:, 1], 1.0 - forecast[:, 1]), correct[:, 1]),
            hard_A=avg(correct[:, 0].float()), cost_A=avg(cost),
            weighted_choice=avg((p - p_intact) * (loss_a - loss_b)), own_brier=avg((f - y) ** 2)))
    return rows


def summarize():
    out = []
    for arch in ARCHS:
        runs = [{r["mode"]: r for r in read_csv(RESULTS / f"triplets_{arch}_{run}.csv")} for run in range(RUNS)]
        for mode in runs[0]:
            for k in runs[0][mode]:
                if k in ("arch", "mode", "run"):
                    continue
                for prefix, baseline in (("", None), ("d_", "intact")):
                    values = [float(r[mode][k]) - (float(r[baseline][k]) if baseline else 0.0) for r in runs]
                    out.append(dict(arch=arch, mode=mode, metric=prefix + k, **interval(values)))
    write_csv(RESULTS / "triplets_summary.csv", out)


if __name__ == "__main__":
    for run in range(RUNS):
        for arch in ARCHS:
            rows = evaluate_triplets(arch, run)
            write_csv(RESULTS / f"triplets_{arch}_{run}.csv", rows)
            print(arch, run, *(f"{r['mode']} {r['match_gap']:.4f}" for r in rows), flush=True)
    summarize()
