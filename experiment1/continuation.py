"""Exploratory continuation: the encoder stays frozen and both outputs are trained again.

    python continuation.py [worker n_workers]

The predictor is refitted on episodes with random checks. The selector starts afresh and learns
from the improvements seen in a second set of such episodes. Evaluates each network before and
after, and writes weights/balanced_*.npz, results/first_*.csv and results/balanced_*.csv.
"""
import sys

from evaluate import *


@torch.no_grad()
def random_checks(net):
    """49,152 episodes, each with one check drawn at random."""
    batches = []
    for _ in range(24):
        ep = generate(2048)
        check = torch.randint(2, (len(ep.offer),))
        rows = torch.arange(len(check))
        valid = ep.luck[rows, check] < ep.offer[rows, check]
        feedback = torch.zeros(len(check), 2, 2)
        feedback[rows, check] = ep.pair[rows, check] * valid[:, None]
        batches.append((net.encode(ep.history), ep.read, feedback.flatten(1), ep.target, ep.offer, check))
    return tuple(torch.cat(x) for x in zip(*batches))


def refit(net, arch, run):
    torch.manual_seed(368000 + 100 * ARCHS.index(arch) + run)
    net.train()

    code, read, feedback, target, offer, check = random_checks(net)
    opt = torch.optim.AdamW(net.out.parameters(), lr=0.002)
    for j in range(384):
        b = slice(128 * j, 128 * (j + 1))
        before = net.predict(code[b], read[b], torch.zeros_like(feedback[b]))
        after = net.predict(code[b], read[b], feedback[b])
        loss = (before - target[b]).square().mean() + (after - target[b]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    code, read, feedback, target, offer, check = random_checks(net)
    with torch.no_grad():
        before = net.predict(code, read, torch.zeros_like(feedback))
        after = net.predict(code, read, feedback)
        improvement = ((before - target).square() - (after - target).square()).mean(1)
    for layer in net.pick:
        if isinstance(layer, nn.Linear):
            layer.reset_parameters()
    opt = torch.optim.AdamW(net.pick.parameters(), lr=0.004)
    for epoch in range(3):
        for b in torch.randperm(len(code)).split(256):
            p = net.select(code[b], offer[b]).sigmoid()
            p_check = torch.where(check[b] == 0, p, 1.0 - p)
            value = (2 * p_check * improvement[b]).mean()  # each check was drawn with probability 1/2
            opt.zero_grad(set_to_none=True)
            (-value).backward()
            opt.step()

    save(net, arch, run, "balanced")
    return net.eval()


if __name__ == "__main__":
    for arch, run in share(sys.argv[1:])[1]:
        net = load(arch, run)
        evaluate_both(net, arch, run, "first")
        evaluate_both(refit(net, arch, run), arch, run, "balanced")
