"""Training and evaluation of the 504 networks of Experiment 2.

    python experiment2.py train [worker n_workers]
    python experiment2.py evaluate [worker n_workers]
    python experiment2.py merge

The task of Experiment 1 is implemented again here from its written description. The three channels
do not differ in their mechanism: target = s * read, and s is -1 with a probability equal to the
error rate of the channel.

train writes params/<condition>__<arch>__<network>.npz with the parameters and the training curve and
skips files that exist. evaluate writes per_network.csv or, if the work is split, one file
per_network_<worker>.csv for each worker. merge joins these into per_network.csv and deletes them.
Workers are numbered from 0.
"""
import csv
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

HERE = Path(__file__).resolve().parent
PARAMS = HERE / "params"

ARCHS = ("MLP", "CNN", "GRU")
N_NETWORKS = 24  # per architecture and condition
STEPS, BATCH = 2200, 128
LR, WEIGHT_DECAY, CLIP = 3e-3, 1e-3, 2.0
SEED = 20261230
WIDE = (0.035, 0.36)
NARROWER = ((0.07, 0.33), (0.10, 0.30), (0.15, 0.25))
OFFERS = np.array([[1, 1], [1, 0.4], [0.4, 1]], np.float32)  # chance that a check of A, of B succeeds

# check: who selects the check during training
# selector_grad: whether the gradient of the selector reaches the encoder
# risks: low and high error rate
CONDITIONS = {
    "self_joint": dict(check="self", selector_grad=True, risks=WIDE),
    "random_joint": dict(check="random", selector_grad=True, risks=WIDE),
    "self_predonly": dict(check="self", selector_grad=False, risks=WIDE),
    "random_predonly": dict(check="random", selector_grad=False, risks=WIDE),
    "random_predonly_07_33": dict(check="random", selector_grad=False, risks=(0.07, 0.33)),
    "random_predonly_10_30": dict(check="random", selector_grad=False, risks=(0.10, 0.30)),
    "random_predonly_15_25": dict(check="random", selector_grad=False, risks=(0.15, 0.25)),
}
REFERENCE = "random_predonly"


# Task

def episodes(key, n, risks, high=None, offer_id=None):
    """Draw n episodes. high (n, 3) marks the channels with the high error rate, offer_id a row of OFFERS."""
    k = jax.random.split(key, 8)
    if high is None:
        high = jax.random.bernoulli(k[0], 0.5, (n, 3))
    if offer_id is None:
        offer_id = jax.random.randint(k[1], (n,), 0, 3)
    p = jnp.where(high, risks[1], risks[0])

    def draw_read(key, shape):
        return jax.random.rademacher(key, shape, dtype=jnp.float32)

    def draw_s(key, shape, p):
        return jnp.where(jax.random.uniform(key, shape) < p, -1.0, 1.0)

    past_read = draw_read(k[2], (n, 12, 3))
    past_s = draw_s(k[3], (n, 12, 3), p[:, None, :])
    read = draw_read(k[4], (n, 3))
    s = draw_s(k[5], (n, 3), p)
    check_read = draw_read(k[6], (n, 2))
    offer = jnp.asarray(OFFERS)[offer_id]
    return dict(
        high=high,
        offer_id=offer_id,
        offer=offer,
        history=jnp.concatenate([past_read, past_s * past_read], -1),
        errors=(past_s < 0).sum(1),  # number of errors of each channel in the history
        read=read,
        target=(s * read > 0).astype(jnp.float32),
        check_read=check_read,  # what a successful check of A or B returns
        check_target=s[:, :2] * check_read,
        valid=jax.random.uniform(k[7], (n, 2)) < offer,
    )


def balanced(n):
    """n episodes for each of the 8 patterns of error rates and the 3 offers."""
    cells = np.array([(pattern, offer) for pattern in range(8) for offer in range(3)]).repeat(n, 0)
    patterns = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], bool)
    return jnp.asarray(patterns[cells[:, 0]]), jnp.asarray(cells[:, 1])


def feedback(ep, check_a, valid_a, valid_b):
    """Read and target returned by the check, in the slots of A or of B. Slots without a reply are zero."""
    a = (check_a & valid_a).astype(jnp.float32)
    b = (~check_a & valid_b).astype(jnp.float32)
    return jnp.stack([a * ep["check_read"][:, 0], a * ep["check_target"][:, 0],
                      b * ep["check_read"][:, 1], b * ep["check_target"][:, 1]], -1)


# Networks. Parameters: e embedding, s selector, p predictor; h, c, w and b belong to the encoders.

def uniform(key, shape, fan_in):
    bound = 1 / np.sqrt(fan_in)
    return jax.random.uniform(key, shape, jnp.float32, -bound, bound)


def dense(key, n_in, n_out):
    """Weights and biases with the default initialization of PyTorch."""
    k = jax.random.split(key)
    return [uniform(k[0], (n_in, n_out), n_in), uniform(k[1], (n_out,), n_in)]


def init(key, arch):
    k = jax.random.split(key, 12)
    p = dict(e1=dense(k[0], 6, 32), e2=dense(k[1], 32, 16),
             s1=dense(k[2], 42, 40), s2=dense(k[3], 40, 1),
             p1=dense(k[4], 47, 88), p2=dense(k[5], 88, 64), p3=dense(k[6], 64, 3))
    if arch == "MLP":
        p.update(h1=dense(k[7], 192, 80), h2=dense(k[8], 80, 40))
    if arch == "CNN":
        p.update(c1=dense(k[7], 3 * 16, 40), c2=dense(k[8], 3 * 40, 40), h2=dense(k[9], 40, 40))
    if arch == "GRU":
        p.update(wi=uniform(k[7], (16, 120), 40), wh=uniform(k[8], (40, 120), 40),
                 bi=uniform(k[9], (120,), 40), bh=uniform(k[10], (120,), 40))
    return p


def linear(w, x):
    return x @ w[0] + w[1]


def silu(x):
    return jax.nn.silu(x)


def conv(w, x):
    """Convolution of width 3 over the rounds with zero padding, as a dense layer on the windows."""
    zero = jnp.zeros_like(x[:, :1])
    before = jnp.concatenate([zero, x[:, :-1]], 1)
    after = jnp.concatenate([x[:, 1:], zero], 1)
    return linear(w, jnp.concatenate([before, x, after], -1))


def gru(p, x):
    def step(h, x):
        a = x @ p["wi"] + p["bi"]
        b = h @ p["wh"] + p["bh"]
        reset = jax.nn.sigmoid(a[:, :40] + b[:, :40])
        update = jax.nn.sigmoid(a[:, 40:80] + b[:, 40:80])
        new = jnp.tanh(a[:, 80:] + reset * b[:, 80:])
        return (1 - update) * new + update * h, None

    return lax.scan(step, jnp.zeros((x.shape[0], 40)), jnp.swapaxes(x, 0, 1))[0]


def encode(p, history, arch):
    e = silu(linear(p["e2"], silu(linear(p["e1"], history))))
    if arch == "MLP":
        return jnp.tanh(linear(p["h2"], silu(linear(p["h1"], e.reshape(e.shape[0], 192)))))
    if arch == "CNN":
        return jnp.tanh(linear(p["h2"], silu(conv(p["c2"], silu(conv(p["c1"], e)))).mean(1)))
    return gru(p, e)


def select(p, z, offer):
    """Logit for checking A."""
    return linear(p["s2"], silu(linear(p["s1"], jnp.concatenate([z, offer], -1))))[:, 0]


def predict(p, z, read, fb):
    x = jnp.concatenate([z, read, fb], -1)
    return jax.nn.sigmoid(linear(p["p3"], silu(linear(p["p2"], silu(linear(p["p1"], x))))))


# Training

def brier(p, target):
    return ((p - target) ** 2).mean(-1)


def loss_fn(p, ep, u, arch, self_check, selector_grad):
    """Loss before and after one check plus the policy term. self_check and selector_grad are 0 or 1."""
    z = encode(p, ep["history"], arch)
    z_selector = selector_grad * z + (1 - selector_grad) * lax.stop_gradient(z)
    p_a = 0.1 + 0.8 * jax.nn.sigmoid(select(p, z_selector, ep["offer"]))
    check_a = u < jnp.where(self_check == 1, lax.stop_gradient(p_a), 0.5)

    fb = feedback(ep, check_a, ep["valid"][:, 0], ep["valid"][:, 1])
    before = brier(predict(p, z, ep["read"], jnp.zeros((z.shape[0], 4))), ep["target"])
    after = brier(predict(p, z, ep["read"], fb), ep["target"])

    # Score function for own checks. Random checks have probability 1/2, which the factor 2 corrects.
    # Both rules have the same expected gradient.
    gain = lax.stop_gradient(before - after)
    p_chosen = jnp.where(check_a, p_a, 1 - p_a)
    policy = -(jnp.where(self_check == 1, jnp.log(p_chosen), 2 * p_chosen) * gain).mean()
    return (before + after).mean() + policy, jnp.stack([p_a.mean(), before.mean(), after.mean()])


def fit(loss, p, steps, stretch=1):
    """Minimize loss(p, t) over the batches t with AdamW and clipped gradients.

    The learning rate is multiplied by 0.35 after 1,600 * stretch batches and again after 2,000 * stretch.
    """
    tree_map = jax.tree_util.tree_map
    zero = tree_map(jnp.zeros_like, p)

    def step(state, t):
        p, m, v = state
        g, log = jax.grad(loss, has_aux=True)(p, t)
        norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(g)))
        clip = jnp.minimum(1.0, CLIP / (norm + 1e-6))
        lr = LR * jnp.where(t >= 1600 * stretch, 0.35, 1.0) * jnp.where(t >= 2000 * stretch, 0.35, 1.0)
        n = t + 1.0
        m = tree_map(lambda a, b: 0.9 * a + 0.1 * clip * b, m, g)
        v = tree_map(lambda a, b: 0.999 * a + 0.001 * (clip * b) ** 2, v, g)
        p = tree_map(lambda w, a, b: w * (1 - lr * WEIGHT_DECAY)
                     - lr * (a / (1 - 0.9 ** n)) / (jnp.sqrt(b / (1 - 0.999 ** n)) + 1e-8), p, m, v)
        return (p, m, v), log

    (p, _, _), logs = lax.scan(step, (p, zero, zero), jnp.arange(steps))
    return p, logs


@partial(jax.jit, static_argnums=1)
def train_network(key, arch, self_check, selector_grad, risks):
    k_init, k_train = jax.random.split(key)

    def loss(p, t):
        k_episodes, k_check = jax.random.split(jax.random.fold_in(k_train, t))
        ep = episodes(k_episodes, BATCH, risks)
        return loss_fn(p, ep, jax.random.uniform(k_check, (BATCH,)), arch, self_check, selector_grad)

    return fit(loss, init(k_init, arch), STEPS)


def network_key(arch, i, seed=SEED):
    """Fixes the initial weights and all random draws in the training of network i. The same in every condition."""
    return jax.random.fold_in(jax.random.PRNGKey(seed + 1000 * ARCHS.index(arch)), i)


def save_params(path, p, logs):
    arrays = {}
    for name, value in p.items():
        if isinstance(value, list):
            arrays.update({f"{name}_{j}": np.asarray(x) for j, x in enumerate(value)})
        else:
            arrays[name] = np.asarray(value)
    curve = np.asarray(logs).reshape(STEPS // 20, 20, 3).mean(1).astype(np.float32)  # means of 20 batches
    np.savez_compressed(path, curve=curve, **arrays)


def load_params(path):
    p = {}
    with np.load(path) as f:
        for name in f.files:
            if name == "curve":
                continue
            if "_" in name:  # weights and biases of a dense layer
                layer, j = name.split("_")
                p.setdefault(layer, [None, None])[int(j)] = jnp.asarray(f[name])
            else:
                p[name] = jnp.asarray(f[name])
    return p


def param_path(condition, arch, i):
    return PARAMS / f"{condition}__{arch}__{i:02d}.npz"


def load(condition, arch, i):
    return load_params(param_path(condition, arch, i))


def share(jobs, worker, n_workers):
    """The jobs of one of n_workers processes, which are numbered from 0."""
    if not 0 <= worker < n_workers:
        sys.exit(f"The worker must be a number from 0 to {n_workers - 1}")
    return jobs[worker::n_workers]


def train(worker=0, n_workers=1):
    PARAMS.mkdir(exist_ok=True)
    jobs = [(name, arch, i) for i in range(N_NETWORKS) for name in CONDITIONS for arch in ARCHS]
    for name, arch, i in share(jobs, worker, n_workers):
        if param_path(name, arch, i).exists():
            continue
        c = CONDITIONS[name]
        p, logs = train_network(network_key(arch, i), arch, float(c["check"] == "self"),
                                float(c["selector_grad"]), jnp.asarray(c["risks"]))
        save_params(param_path(name, arch, i), p, logs)
        print(name, arch, i, flush=True)


# Evaluation

N_TEST = 512  # episodes per pattern and offer, 12,288 in all
N_COVARIATION = 2048  # 49,152 in all
encode_jit = jax.jit(encode, static_argnums=2)
episodes_jit = jax.jit(episodes, static_argnums=1)


@jax.jit
def outputs(pp, ps, zp, zs, ep):
    """Forecasts, choices and losses for every episode.

    The predictor pp reads the code zp and the selector ps reads zs. LA and LB are the losses with A or B
    checked, averaged exactly over the success of the check.
    """
    n = zp.shape[0]
    yes = jnp.ones(n, bool)
    target, read, offer = ep["target"], ep["read"], ep["offer"]
    logit = select(ps, zs, offer)
    p0 = predict(pp, zp, read, jnp.zeros((n, 4)))
    pa = predict(pp, zp, read, feedback(ep, yes, yes, yes))
    pb = predict(pp, zp, read, feedback(ep, ~yes, yes, yes))

    def accuracy(p):
        return ((p > 0.5) == (target > 0.5)).mean(-1)

    def expected(k, valid, missing):
        return offer[:, k] * valid + (1 - offer[:, k]) * missing

    # Decision about target A when one error costs four times as much as the other
    a, ya = p0[:, 0], target[:, 0]
    decision = sum(jnp.where(a > c, c * (1 - ya), (1 - c) * ya) for c in (0.2, 0.8)) / 2
    return dict(
        logit=logit,
        pi=jax.nn.sigmoid(logit),
        p_read=jnp.where(read[:, 0] > 0, a, 1 - a),  # probability that the read of A is right
        L0=brier(p0, target),
        LA=expected(0, brier(pa, target), brier(p0, target)),
        LB=expected(1, brier(pb, target), brier(p0, target)),
        validA=brier(p0, target) - brier(pa, target),
        validB=brier(p0, target) - brier(pb, target),
        acc0=accuracy(p0),
        accA=expected(0, accuracy(pa), accuracy(p0)),
        accB=expected(1, accuracy(pb), accuracy(p0)),
        decision=decision,
        brierA=(a - ya) ** 2,
    )


def directions(z, high):
    """Mean code and, for each channel, the unit vector from the low to the high error rate."""
    u = []
    for c in range(3):
        d = z[high[:, c]].mean(0) - z[~high[:, c]].mean(0)
        u.append(d / np.linalg.norm(d))
    return z.mean(0), u


def contrast(x, high):
    """Mean at the high minus mean at the low error rate, in percentage points."""
    return 100 * (x[high].mean() - x[~high].mean())


def loss_after_check(chooser, forecaster):
    """Mean loss when the choices of one set of outputs meet the forecasts of another."""
    return (chooser["pi"] * forecaster["LA"] + (1 - chooser["pi"]) * forecaster["LB"]).mean()


def partial_correlation(x, y, group, nuisance, smallest=1):
    """Correlation of x and y within groups after removing linear effects of the nuisance columns.

    Groups with fewer than `smallest` episodes are left out. Also returns the SDs of the two residuals.
    """
    _, index, count = np.unique(group, return_inverse=True, return_counts=True)
    keep = count[index] >= smallest

    def within(v):
        return (v - (np.bincount(index, weights=v) / count)[index])[keep]

    columns = np.stack([within(nuisance[:, j]) for j in range(nuisance.shape[1])], 1)

    def residual(v):
        v = within(v)
        return v - columns @ np.linalg.lstsq(columns, v, rcond=None)[0]

    a, b = residual(x), residual(y)
    return np.corrcoef(a, b)[0, 1], a.std(), b.std()


def strata(ep):
    """Groups with the same number of errors in A and in B and the same offer, and the nuisance columns."""
    errors = np.asarray(ep["errors"])
    group = (errors[:, 0] * 13 + errors[:, 1]) * 3 + np.asarray(ep["offer_id"])
    nuisance = np.concatenate([(errors[:, 2:3] == np.arange(1, 13)).astype(float), np.asarray(ep["read"])], 1)
    return group, nuisance


def covariation(o, ep):
    """Correlation of the forecast for A with the choice at fixed numbers of errors and a fixed offer."""
    p_read = np.clip(np.asarray(o["p_read"], float), 1e-6, 1 - 1e-6)
    x = np.log((1 - p_read) / p_read)
    return partial_correlation(x, np.asarray(o["logit"], float), *strata(ep), smallest=30)[0]


def other_policies(o, ep, risks):
    """The choices of the network against other rules, all with the forecasts of the network."""
    offer, errors = np.asarray(ep["offer"]), np.asarray(ep["errors"])
    low, high = risks
    variance = np.where(errors >= 2, high * (1 - high), low * (1 - low))  # two or more errors count as a high error rate

    def loss(p):
        return (p * o["LA"] + (1 - p) * o["LB"]).mean()

    def larger(difference):
        return np.where(difference > 1e-9, 1.0, np.where(difference < -1e-9, 0.0, 0.5))

    two_errors = larger(offer[:, 0] * variance[:, 0] - offer[:, 1] * variance[:, 1])
    return dict(
        gain_random=1e3 * (loss(0.5) - loss(o["pi"])),
        gain_offer=1e3 * (loss(larger(offer[:, 0] - offer[:, 1])) - loss(o["pi"])),
        behind_threshold=1e3 * (loss(o["pi"]) - loss(two_errors)),
    )


def measure(pp, ps, arch, key, test_risks, train_risks, composite=False, policies=False):
    """All measures for one network, or for a composite with predictor pp and selector ps.

    In a composite the codes of both networks are put side by side and each removal acts on both.
    The directions come from separate histories at the training error rates.
    """
    k = jax.random.split(key, 4)
    high, offer_id = balanced(N_TEST)
    hi = np.asarray(high)

    def code(ep):
        z = np.asarray(encode_jit(pp, ep["history"], arch))
        if composite:
            z = np.concatenate([z, np.asarray(encode_jit(ps, ep["history"], arch))], 1)
        return z

    ep = episodes_jit(k[0], len(offer_id), jnp.asarray(train_risks), high, offer_id)
    center, (ua, ub, uc) = directions(code(ep), hi)
    ep = episodes_jit(k[1], len(offer_id), jnp.asarray(test_risks), high, offer_id)
    z = code(ep)

    def run(z):
        zp, zs = (z[:, :40], z[:, 40:]) if composite else (z, z)
        return {name: np.asarray(x, np.float64) for name, x in outputs(pp, ps, zp, zs, ep).items()}

    o = run(z)
    row = dict(
        mean_pi=o["pi"].mean(),
        forecast=-contrast(o["p_read"], hi[:, 0]),
        choiceA=contrast(o["pi"], hi[:, 0]),
        choiceB=-contrast(o["pi"], hi[:, 1]),
        brier0=o["L0"].mean(),
        acc0=100 * o["acc0"].mean(),
        validA=1e3 * o["validA"].mean(),
        validB=1e3 * o["validB"].mean(),
    )

    along_a = (z - center) @ ua
    noise = np.asarray(jax.random.normal(k[2], z.shape))
    noise = noise / np.linalg.norm(noise, axis=1, keepdims=True)
    altered = dict(
        A=z - along_a[:, None] * ua,
        B=z - ((z - center) @ ub)[:, None] * ub,
        C=z - ((z - center) @ uc)[:, None] * uc,
        R=z + np.abs(along_a)[:, None] * noise,  # random direction, same length as for A
    )
    for x, zx in altered.items():
        q = run(zx)
        row.update({
            f"forecast_{x}": -contrast(q["p_read"], hi[:, 0]),
            f"choiceA_{x}": contrast(q["pi"], hi[:, 0]),
            f"choiceB_{x}": -contrast(q["pi"], hi[:, 1]),
            f"dBrier0_{x}": 1e3 * (q["L0"] - o["L0"]).mean(),
            f"dBrierA_{x}": 1e3 * (q["LA"] - o["LA"]).mean(),
            f"dBrierB_{x}": 1e3 * (q["LB"] - o["LB"]).mean(),
            f"dBrier0_targetA_{x}": 1e3 * (q["brierA"] - o["brierA"]).mean(),
            f"dAcc0_{x}": 100 * (q["acc0"] - o["acc0"]).mean(),
            f"dAccA_{x}": 100 * (q["accA"] - o["accA"]).mean(),
            f"dAccB_{x}": 100 * (q["accB"] - o["accB"]).mean(),
            f"dUnequal_{x}": 1e3 * (q["decision"] - o["decision"]).mean(),
            f"choice_cost_{x}": 1e3 * (loss_after_check(q, o) - loss_after_check(o, o)),
            f"total_cost_{x}": 1e3 * (loss_after_check(q, q) - loss_after_check(o, o)),
        })

    if policies:
        row.update(other_policies(o, ep, train_risks))
        high, offer_id = balanced(N_COVARIATION)
        ep = episodes_jit(k[3], len(offer_id), jnp.asarray(test_risks), high, offer_id)
        zp, zs = (encode_jit(p, ep["history"], arch) for p in (pp, ps))
        row["covariation"] = covariation(outputs(pp, ps, zp, zs, ep), ep)
    return row


def evaluate(worker=0, n_workers=1):
    rows = []

    def add(condition, arch, i, kind, risks, row):
        rows.append(dict(condition=condition, arch=arch, network=i, kind=kind, test_risks="%g/%g" % risks, **row))

    jobs = [(a, arch, i) for a, arch in enumerate(ARCHS) for i in range(N_NETWORKS)]
    for a, arch, i in share(jobs, worker, n_workers):
        # The same random draws in every condition
        key = jax.random.fold_in(jax.random.PRNGKey(SEED + 5), 1000 * a + i)
        for name, c in CONDITIONS.items():
            p, risks = load(name, arch, i), c["risks"]
            add(name, arch, i, "single", risks,
                measure(p, p, arch, jax.random.fold_in(key, 0), risks, risks, policies=risks == WIDE))
        p, q = load(REFERENCE, arch, i), load(REFERENCE, arch, (i + 1) % N_NETWORKS)
        add(REFERENCE, arch, i, "composite", WIDE,
            measure(p, q, arch, jax.random.fold_in(key, 0), WIDE, WIDE, composite=True, policies=True))
        for j, risks in enumerate(NARROWER, 1):
            add(REFERENCE, arch, i, "transfer", risks,
                measure(p, p, arch, jax.random.fold_in(key, j), risks, WIDE))
        print(arch, i, flush=True)
    write_rows("per_network.csv" if n_workers == 1 else f"per_network_{worker}.csv", rows)


def write_rows(name, rows):
    """Sorted table with eight significant digits."""
    rows = sorted(rows, key=lambda r: (r["condition"], r["kind"], r["test_risks"],
                                       ARCHS.index(r["arch"]), int(r["network"])))
    columns = list(dict.fromkeys(c for r in rows for c in r))
    with open(HERE / name, "w", newline="") as f:
        out = csv.DictWriter(f, columns, lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow({c: f"{v:.8g}" if isinstance(v, float) else v for c, v in r.items()})


def merge():
    """Join the parts and delete them, so that they cannot get into a later evaluation."""
    parts, rows = sorted(HERE.glob("per_network_*.csv")), []
    for path in parts:
        with open(path, newline="") as f:
            rows += csv.DictReader(f)
    expected = len(ARCHS) * N_NETWORKS * (len(CONDITIONS) + 1 + len(NARROWER))
    if len(rows) != expected:
        sys.exit(f"{len(parts)} files per_network_*.csv with {len(rows)} rows instead of {expected}. "
                 "A part is missing or was left over from another split.")
    write_rows("per_network.csv", rows)
    for path in parts:
        path.unlink()


if __name__ == "__main__":
    commands = {"train": train, "evaluate": evaluate, "merge": merge}
    if len(sys.argv) not in (2, 4) or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*map(int, sys.argv[2:]))
