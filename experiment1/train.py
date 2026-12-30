"""Initial training of the 24 networks (8 per architecture).

    python train.py [worker n_workers]

Replaces weights/<arch>_<run>.npz and writes results/train_<worker>.csv. The stored tables come from
two processes. With another split, delete them first.
"""
import csv
import sys
import time

from model import *


def train(arch, run):
    seed = 350000 + 100 * ARCHS.index(arch) + run
    torch.manual_seed(seed)
    net = Network(arch)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    start = time.time()
    logs = []
    for step in range(1, STEPS + 1):
        if step in (1601, 2001):
            opt.param_groups[0]["lr"] *= 0.35
        loss, log = net.training_loss(generate(BATCH))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        logs.append(log)
    logs = torch.stack(logs).numpy()
    assert np.isfinite(logs).all()
    save(net, arch, run)
    n_params = sum(p.numel() for p in net.parameters())
    return [arch, run, seed, n_params, *logs[:100].mean(0), *logs[-200:].mean(0), round(time.time() - start, 2)]


if __name__ == "__main__":
    worker, jobs = share(sys.argv[1:])
    WEIGHTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"train_{worker}.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arch", "run", "seed", "params", "early_base", "early_final", "early_pA",
                      "late_base", "late_final", "late_pA", "seconds"])
        for arch, run in jobs:
            row = train(arch, run)
            print(*row, flush=True)
            out.writerow(row)
            f.flush()
