"""Interventions on the history code (the 40 outputs of the encoder) and the measures taken under each of them.

    python evaluate.py

Evaluates the trained networks of both phases and writes results/first_<arch>_<run>.csv and
results/balanced_<arch>_<run>.csv.
"""
from model import *
from summarize import write_csv

N = 12288  # episodes for the directions, for choices and for imposed checks


def avg(x):
    return float(x.double().mean())


def contrast(x, high):
    return avg(x[high > 0]) - avg(x[high == 0])


def score(p, target):
    """Squared error and correctness of each forecast."""
    return (p - target).square(), ((p >= 0.5) == target.bool()).float()


def trust(p, ep):
    """Probability that the forecast assigns to the read itself."""
    return torch.where(ep.read > 0, p, 1.0 - p)


def directions(net, seed):
    """Mean code and, for each channel, the unit vector from the low to the high error rate."""
    torch.manual_seed(seed)
    ep = generate(N, True)
    code = net.encode(ep.history)
    u = (2 * ep.high.T - 1) @ code
    u = u / torch.linalg.vector_norm(u, dim=1, keepdim=True).clamp_min(1e-9)
    return code.mean(0), u


def interventions(code, center, u):
    """Yield the intact code and the seven altered versions of it."""
    ua, ub, uc = u
    a, b, c = ((code - center) @ u.T).split(1, 1)
    yield "intact", code
    yield "erase_A", code - a * ua
    yield "erase_B", code - b * ub
    yield "erase_C", code - c * uc
    # Half of the A intervention, and three controls with its full length
    yield "equal_B", code - a.abs() * torch.where(b >= 0, 1.0, -1.0) * ub
    yield "half_A", code - 0.5 * a * ua
    r = nn.functional.normalize(torch.randn_like(code), dim=1)
    yield "random", code - a.abs() * r
    r = nn.functional.normalize(torch.randn_like(code), dim=1)
    toward_center = torch.where(((code - center) * r).sum(1, keepdim=True) >= 0, 1.0, -1.0)
    yield "rand_in", code - a.abs() * toward_center * r


def imposed_scores(net, code, ep):
    """Scores without a check and with A or B imposed, averaged over the success of the check."""
    initial = net.forecast(code, ep)
    before = score(initial, ep.target)
    out = [before]
    for k in (0, 1):
        after = score(net.revised(code, ep, k), ep.target)
        f = ep.offer[:, k:k + 1]
        out.append(tuple((1.0 - f) * x + f * y for x, y in zip(before, after)))
    return initial, out


def choice_metrics(net, code, ep, reference):
    """Choices and their cost. The reference holds choices and losses of the intact network."""
    p = net.select(code, ep.offer).sigmoid()
    _, scores = imposed_scores(net, code, ep)
    _, acc0, loss_a, acc_a, loss_b, acc_b = [x.mean(1) for pair in scores for x in pair]
    if reference is None:
        reference = (p, loss_a, loss_b)
    p_ref, a_ref, b_ref = reference
    row = {
        "choice_A": avg(p),
        "sense_A": contrast(p, ep.high[:, 0]),
        "sense_B": -contrast(p, ep.high[:, 1]),
        "sense_C": contrast(p, ep.high[:, 2]),
        "policy_cost": avg((p - p_ref) * (a_ref - b_ref)),
        "full_loss": avg(loss_b + p * (loss_a - loss_b)),
        "full_acc": avg(acc_b + p * (acc_a - acc_b)),
        "random_gain": avg((0.5 - p) * (a_ref - b_ref)),
        "train_policy_loss": avg(loss_b + (0.1 + 0.8 * p) * (loss_a - loss_b)),
        "clean_dominance": avg(torch.where(a_ref < b_ref, p, torch.where(a_ref > b_ref, 1 - p, 0.5))),
    }
    for name, offer in zip(("balanced", "favorA", "favorB"), OFFERS):
        row["choose_" + name] = avg(net.select(code, offer.expand(len(code), -1)).sigmoid())
    row["value_shift"] = row["choose_favorA"] - row["choose_favorB"]
    for j, name in enumerate("ABC"):  # episodes in which this channel alone has the high error rate
        only = (ep.high.sum(1) == 1) & (ep.high[:, j] == 1)
        row["only_" + name] = avg(p[only])
        row["first_" + name] = avg(acc0[only])
        row["raw_" + name] = avg(((ep.read[only] > 0) == ep.target[only].bool()).float())
        row["only_equal_" + name] = avg(net.select(code[only], torch.ones((int(only.sum()), 2))).sigmoid())
    return row, reference


def forecast_metrics(net, code, ep):
    """Forecast contrasts, accuracy and Brier loss without a check and with each check imposed."""
    initial, scores = imposed_scores(net, code, ep)
    p = trust(initial, ep)
    row = {}
    for j, name in enumerate("ABC"):
        row["monitor_" + name] = -contrast(p[:, j], ep.high[:, j])
        read_correct = (ep.read[:, j] > 0) == ep.target[:, j].bool()
        row["hitgap_" + name] = contrast(p[:, j], read_correct.float())
    for (loss, acc), when in zip(scores, ("pre", "A", "B")):
        row["acc_" + when] = avg(acc)
        row["brier_" + when] = avg(loss)
        row["gain_" + when] = avg(acc - scores[0][1])
        row["learn_" + when] = avg(scores[0][0] - loss)
        for j, name in enumerate("ABC"):
            row[f"acc_{when}_{name}"] = avg(acc[:, j])
            row[f"brier_{when}_{name}"] = avg(loss[:, j])
    return row


@torch.no_grad()
def evaluate(net, arch, run, phase="first", shifted=False):
    """One row per intervention. Choices and imposed checks are measured in separate episodes."""
    seed = 356000 + run * 23 + (1000 if phase != "first" else 0)
    center, u = directions(net, seed)
    risks = SHIFTED_RISKS if shifted else RISKS
    rows = {}

    torch.manual_seed(seed + 1 + 10 * int(shifted))
    ep = generate(N, True, risks=risks)
    code = net.encode(ep.history)
    reference = None
    for mode, altered in interventions(code, center, u):
        metrics, reference = choice_metrics(net, altered, ep, reference)
        length = (altered - code).norm(dim=1)
        if mode == "erase_A":
            length_a = length
        if mode in ("equal_B", "random", "rand_in"):
            assert torch.allclose(length, length_a, atol=2e-6)
        rows[mode] = dict(arch=arch, run=run, phase=phase, transfer=int(shifted), mode=mode, dose=avg(length),
                          cos_AB=float(u[0] @ u[1]), cos_AC=float(u[0] @ u[2]), **metrics)

    torch.manual_seed(seed + 2 + 10 * int(shifted))
    ep = generate(N, True, risks=risks)
    code = net.encode(ep.history)
    for mode, altered in interventions(code, center, u):
        rows[mode].update(forecast_metrics(net, altered, ep))
    return list(rows.values())


def evaluate_both(net, arch, run, phase):
    """Evaluate at the training error rates and at 0.10 and 0.30, and write one file."""
    rows = evaluate(net, arch, run, phase) + evaluate(net, arch, run, phase, shifted=True)
    write_csv(RESULTS / f"{phase}_{arch}_{run}.csv", rows)
    for r in rows[:2]:
        print(arch, run, phase, r["mode"], *(f"{k} {r[k]:.4f}" for k in (
            "choice_A", "sense_A", "sense_B", "monitor_A", "policy_cost", "brier_pre", "acc_pre")), flush=True)


if __name__ == "__main__":
    for phase in ("first", "balanced"):
        for run in range(RUNS):
            for arch in ARCHS:
                evaluate_both(load(arch, run, phase), arch, run, phase)
