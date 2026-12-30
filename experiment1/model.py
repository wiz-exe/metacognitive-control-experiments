"""Task and networks of Experiment 1.

Each of the three channels has an error rate, the probability that a read has the opposite sign of
its target. The errors arise in different ways: in A the memory stores the wrong sign, in B the
target changes its sign after a correct update, and in C the input is wrong. Reads and targets do
not show which of these happened.
"""
import os
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
WEIGHTS = HERE / "weights"

ARCHS = ("mlp", "conv", "gru")
RUNS = 8
ROUNDS = 12  # rounds of history
CODE = 40  # units of the history code
STEPS = 2200
BATCH = 128
RISKS = (0.035, 0.36)  # low and high error rate
SHIFTED_RISKS = (0.10, 0.30)  # used for tests only
OFFERS = torch.tensor([[1.0, 1.0], [1.0, 0.4], [0.4, 1.0]])  # chance that a check of A, of B succeeds


class Episodes(NamedTuple):
    history: torch.Tensor  # (n, 12, 6): reads of A, B, C, then their targets, coded -1 and 1
    read: torch.Tensor  # (n, 3): the new reads
    target: torch.Tensor  # (n, 3): their targets, coded 0 and 1
    pair: torch.Tensor  # (n, 2, 2): read and target that a successful check of A or B returns
    offer: torch.Tensor  # (n, 2): probability that a check of A or B succeeds
    flip: torch.Tensor  # (n,): random sign that swaps the two sides of the choice
    high: torch.Tensor  # (n, 3): 1 where a channel has the high error rate
    luck: torch.Tensor  # (n, 2): uniform draws that settle whether a check succeeds


def random_sign(*shape):
    return (torch.rand(*shape) > 0.5).float() * 2.0 - 1.0


def write(old, observed, gain):
    """One update of a memory weight. A gain of -1 stores the wrong sign."""
    return old + gain * (observed - old)


def generate(n, balanced=False, high=None, risks=RISKS):
    """Draw n episodes. If balanced, all patterns of error rates and all offers are equally frequent."""
    if high is not None:
        high = high.float()
    elif balanced:
        assert n % 24 == 0
        pattern = torch.arange(n) % 8
        high = torch.stack([((pattern >> j) & 1).float() for j in range(3)], 1)
    else:
        high = (torch.rand(n, 3) < 0.5).float()

    p = risks[0] + (risks[1] - risks[0]) * high
    s = 1.0 - 2.0 * (torch.rand(n, ROUNDS + 1, 3) < p[:, None, :]).float()
    x = random_sign(n, ROUNDS + 1, 3)

    observed = x.clone()
    observed[:, :, 2] *= s[:, :, 2]  # C: corrupted input
    gain = torch.ones_like(observed)
    gain[:, :, 0] = s[:, :, 0]  # A: wrong sign written
    memory = write(torch.zeros_like(observed), observed, gain)
    y = x.clone()
    y[:, :, 1] *= s[:, :, 1]  # B: world reversed after writing
    history = torch.cat([memory[:, :ROUNDS], y[:, :ROUNDS]], 2)

    # A check returns another read and target of the channel, with the same s as the new read.
    x2 = random_sign(n, 2)
    read2 = write(torch.zeros_like(x2), x2, gain[:, -1, :2])
    y2 = x2.clone()
    y2[:, 1] *= s[:, -1, 1]
    pair = torch.stack([read2, y2], -1)

    j = (torch.arange(n) // 8) % 3 if balanced else torch.randint(3, (n,))
    return Episodes(history, memory[:, -1], (y[:, -1] + 1.0) * 0.5, pair, OFFERS[j],
                    random_sign(n), high, torch.rand(n, 2))


class Network(nn.Module):
    """Encoder of the history, predictor of the three targets and selector of the check."""

    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        self.emb = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        if arch == "mlp":
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(ROUNDS * 16, 80), nn.SiLU(),
                                     nn.Linear(80, CODE), nn.Tanh())
        elif arch == "conv":
            self.net = nn.Sequential(nn.Conv1d(16, 40, 3, padding=1), nn.SiLU(),
                                     nn.Conv1d(40, 40, 3, padding=1), nn.SiLU(),
                                     nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                     nn.Linear(40, CODE), nn.Tanh())
        elif arch == "gru":
            self.net = nn.GRU(16, CODE, batch_first=True)
        else:
            raise ValueError(arch)
        self.pick = nn.Sequential(nn.Linear(CODE + 2, 40), nn.SiLU(), nn.Linear(40, 1))
        self.out = nn.Sequential(nn.Linear(CODE + 3 + 4, 88), nn.SiLU(),
                                 nn.Linear(88, 64), nn.SiLU(), nn.Linear(64, 3))

    def encode(self, history):
        e = self.emb(history)
        if self.arch == "gru":
            return self.net(e)[1][-1]
        return self.net(e.transpose(1, 2) if self.arch == "conv" else e)

    def select(self, code, offer):
        """Logit for checking A."""
        return self.pick(torch.cat((code, offer), 1)).flatten()

    def predict(self, code, read, feedback):
        return self.out(torch.cat([code, read, feedback], 1)).sigmoid()

    def forecast(self, code, ep):
        """Forecast before any check."""
        return self.predict(code, ep.read, ep.read.new_zeros((len(code), 4)))

    def revised(self, code, ep, k):
        """Forecast after a successful check of A (k = 0) or B (k = 1)."""
        feedback = torch.zeros((len(code), 4))
        feedback[:, 2 * k:2 * k + 2] = ep.pair[:, k]
        return self.predict(code, ep.read, feedback)

    def training_loss(self, ep):
        code = self.encode(ep.history)
        before = (self.forecast(code, ep) - ep.target).square().mean(1)

        # The flip exchanges the sides of the choice and the sign of the logit together.
        logit = self.select(code, ep.offer)
        p_left = 0.1 + 0.8 * torch.sigmoid(ep.flip * logit)
        left = torch.rand_like(p_left) < p_left
        check = (left != (ep.flip > 0)).long()

        rows = torch.arange(len(code))
        valid = ep.luck[rows, check] < ep.offer[rows, check]
        feedback = torch.zeros((len(code), 2, 2))
        feedback[rows, check] = ep.pair[rows, check] * valid[:, None]
        after = (self.predict(code, ep.read, feedback.flatten(1)) - ep.target).square().mean(1)

        # Score-function gradient, with the loss before the check as baseline.
        p_chosen = torch.where(left, p_left, 1.0 - p_left)
        policy = (after - before).detach() * p_chosen.log()
        log = torch.stack((before.mean(), after.mean(), (check == 0).float().mean())).detach()
        return (before + after + policy).mean(), log


def load(arch, run, phase="first"):
    """Trained network: phase 'first' after the initial training, 'balanced' after the continuation."""
    prefix = "balanced_" if phase == "balanced" else ""
    net = Network(arch)
    with np.load(WEIGHTS / f"{prefix}{arch}_{run}.npz", allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return net.eval()


def save(net, arch, run, phase="first"):
    prefix = "balanced_" if phase == "balanced" else ""
    np.savez(WEIGHTS / f"{prefix}{arch}_{run}.npz",
             **{k: v.detach().numpy() for k, v in net.state_dict().items()})


def share(numbers):
    """Worker number and the networks (arch, run) of this process, from the arguments [worker n_workers]."""
    if len(numbers) not in (0, 2):
        sys.exit("Give no numbers or two, for example 0 2 and 1 2 for two processes")
    worker, n_workers = map(int, numbers or (0, 1))
    if not 0 <= worker < n_workers:
        sys.exit(f"The worker must be a number from 0 to {n_workers - 1}")
    return worker, [(ARCHS[j % 3], j // 3) for j in range(worker, len(ARCHS) * RUNS, n_workers)]
