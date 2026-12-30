"""Follow-up analyses of the 72 reference networks of Experiment 2 (plan.md, points 4 to 10).

    python followup.py networks [worker n_workers]   covariation, classifiers, removals, aimed intervention
    python followup.py extra [worker n_workers]      longer training of two weak networks (random_joint)
                                                     and of 24 new ones at 0.15 and 0.25 (points 8 and 9)
    python followup.py average [worker n_workers]    complete removal with 16 and 256 histories (not planned)

Reads the trained networks in ../experiment2/params/. The commands write followup_<worker>.csv,
extra_<worker>.csv and average_<worker>.csv, a single process only the file with number 0. The stored
files come from four processes. Delete them before a run with another split, because summarize.py and
../figures/make_figures.py join all files of a kind.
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
sys.path.insert(0, str(HERE.parent / "experiment2"))
import experiment2 as e2

SEED = 20270103
LOW, HIGH = e2.WIDE
VAR_P = (HIGH - LOW) ** 2 / 4  # variance and mean of the error rate
MEAN_P = (HIGH + LOW) / 2
select_jit = jax.jit(e2.select)


def ideal_error_rate(errors):
    """Posterior mean error rate of the ideal observer after this number of errors in 12 rounds."""
    at_low = LOW ** errors * (1 - LOW) ** (12 - errors)
    at_high = HIGH ** errors * (1 - HIGH) ** (12 - errors)
    return (LOW * at_low + HIGH * at_high) / (at_low + at_high)


def log_odds_wrong(p, z, read):
    """Forecast for A as the log odds that the read of A is wrong."""
    a = e2.predict(p, z, read, jnp.zeros((z.shape[0], 4)))[:, 0]
    p_read = jnp.clip(jnp.where(read[:, 0] > 0, a, 1 - a), 1e-6, 1 - 1e-6)
    return jnp.log((1 - p_read) / p_read)


log_odds_jit = jax.jit(log_odds_wrong)


def draw(key, n):
    """n episodes per pattern of error rates and offer."""
    high, offer_id = e2.balanced(n)
    return e2.episodes_jit(key, len(offer_id), jnp.asarray(e2.WIDE), high, offer_id)


def errors_in_a(ep):
    return np.asarray(ep["errors"])[:, 0]


def true_rate(ep, low=LOW, high=HIGH):
    """Error rate of A in every episode."""
    return np.where(np.asarray(ep["high"])[:, 0], high, low)


# Covariation of forecast and choice

def covariation(pp, ps, arch, k):
    """Correlation of forecast and choice, with more and more of the evidence held fixed.

    counts: numbers of errors in A and B and the offer
    order: also the position of every error, linearly
    history: the whole history of errors. 1,024 histories, each with 48 random assignments of signs.
    """
    def forecast_and_logit(history, read, offer):
        x = log_odds_jit(pp, e2.encode_jit(pp, history, arch), read)
        y = select_jit(ps, e2.encode_jit(ps, history, arch), offer)
        return np.asarray(x, float), np.asarray(y, float)

    ep = draw(k[0], e2.N_COVARIATION)
    x, y = forecast_and_logit(ep["history"], ep["read"], ep["offer"])
    group, nuisance = e2.strata(ep)
    history = np.asarray(ep["history"])
    positions = (history[:, :, 3:] * history[:, :, :3] < 0).reshape(len(history), 36).astype(float)
    counts = e2.partial_correlation(x, y, group, nuisance, smallest=30)[0]
    order = e2.partial_correlation(x, y, group, np.concatenate([nuisance, positions], 1), smallest=30)[0]

    n, repeats = 1024, 48
    ep = e2.episodes_jit(k[1], n, jnp.asarray(e2.WIDE))
    history = np.asarray(ep["history"])
    s = np.repeat(history[:, :, 3:] * history[:, :, :3], repeats, 0)
    rng = np.random.default_rng(np.asarray(k[2]).tolist())
    signs = rng.choice([-1.0, 1.0], (n * repeats, 12, 3)).astype(np.float32)
    read = rng.choice([-1.0, 1.0], (n * repeats, 3)).astype(np.float32)
    x, y = forecast_and_logit(jnp.asarray(np.concatenate([signs, s * signs], -1)), jnp.asarray(read),
                              jnp.asarray(np.repeat(np.asarray(ep["offer"]), repeats, 0)))
    fixed, sd_forecast, sd_choice = e2.partial_correlation(
        x, y, np.repeat(np.arange(n), repeats), read.astype(float))
    return dict(cov_counts=counts, cov_order=order, cov_history=fixed,
                sd_forecast=sd_forecast, sd_choice=sd_choice)


# Removal of the information about A

def mean_code_by_count(z, errors):
    """Mean code for each number of errors in A. Numbers seen fewer than 20 times take the previous mean."""
    means = np.stack([z[errors == k].mean(0) if (errors == k).sum() >= 20 else np.full(z.shape[1], np.nan)
                      for k in range(13)])
    for k in range(13):
        if np.isnan(means[k, 0]):
            means[k] = means[k - 1]
    return means


@partial(jax.jit, static_argnums=(1, 4))
def complete_removal(p, arch, history, key, n_histories=16):
    """Mean code over random histories of A, with the histories of B and C as they were."""
    n = history.shape[0]

    def add(total, key):
        k_high, k_read, k_s = jax.random.split(key, 3)
        rate = jnp.where(jax.random.bernoulli(k_high, 0.5, (n, 1)), HIGH, LOW)
        read = jax.random.rademacher(k_read, (n, 12), dtype=jnp.float32)
        s = jnp.where(jax.random.uniform(k_s, (n, 12)) < rate, -1.0, 1.0)
        changed = history.at[:, :, 0].set(read).at[:, :, 3].set(s * read)
        return total + e2.encode(p, changed, arch), None

    return lax.scan(add, jnp.zeros((n, 40)), jax.random.split(key, n_histories))[0] / n_histories


class Removal:
    """The three removals for one network: linear, mean code for each number of errors, complete."""

    def __init__(self, p, arch, k_direction, k_means):
        self.p, self.arch = p, arch
        ep = draw(k_direction, e2.N_TEST)
        self.center, (self.u, _, _) = e2.directions(self.code(ep), np.asarray(ep["high"]))
        ep = draw(k_means, 4096)
        self.means = mean_code_by_count(self.code(ep), errors_in_a(ep))

    def code(self, ep):
        return np.asarray(e2.encode_jit(self.p, ep["history"], self.arch))

    def along(self, z):
        return (z - self.center) @ self.u

    def versions(self, ep, key):
        z = self.code(ep)
        return dict(
            z0=z,
            z1=z - self.along(z)[:, None] * self.u,
            z2=z - self.means[errors_in_a(ep)] + self.center,
            z3=np.asarray(complete_removal(self.p, self.arch, ep["history"], key)),
        )


# Classifiers of the error rate of A

def probe_logit(w, x):
    for layer in w[:-1]:
        x = e2.silu(e2.linear(layer, x))
    return e2.linear(w[-1], x)[:, 0]


@partial(jax.jit, static_argnums=(3, 4))
def fit_probe(key, x, label, hidden, steps):
    """Logistic classifier of the error rate, linear or with two hidden layers (AdamW, cosine schedule)."""
    sizes = [x.shape[1], 128, 64, 1] if hidden else [x.shape[1], 1]
    k = jax.random.split(key, len(sizes))
    w = [e2.dense(k[j], sizes[j], sizes[j + 1]) for j in range(len(sizes) - 1)]
    tree_map = jax.tree_util.tree_map
    zero = tree_map(jnp.zeros_like, w)

    def step(state, t):
        w, m, v = state
        batch = jax.random.randint(jax.random.fold_in(k[-1], t), (1024,), 0, x.shape[0])

        def loss(w):
            logit = probe_logit(w, x[batch])
            return (jnp.logaddexp(0.0, logit) - label[batch] * logit).mean()

        g = jax.grad(loss)(w)
        lr = 3e-3 * 0.5 * (1 + jnp.cos(jnp.pi * t / steps))
        n = t + 1.0
        m = tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        w = tree_map(lambda w, a, b: w * (1 - lr * 1e-4)
                     - lr * (a / (1 - 0.9 ** n)) / (jnp.sqrt(b / (1 - 0.999 ** n)) + 1e-8), w, m, v)
        return (w, m, v), None

    return lax.scan(step, (w, zero, zero), jnp.arange(steps))[0][0]


def probe_information(removal, k_train, k_test, k_fit, k_train_removal, k_test_removal):
    """Percentage of the information of the ideal observer that a classifier recovers from each code."""
    train, test = draw(k_train, 4096), draw(k_test, 2048)
    z_train, z_test = removal.versions(train, k_train_removal), removal.versions(test, k_test_removal)
    label = jnp.asarray(np.asarray(train["high"])[:, 0], jnp.float32)
    rate = true_rate(test)
    ideal = VAR_P - ((ideal_error_rate(errors_in_a(test).astype(float)) - rate) ** 2).mean()

    out = {}
    for n, version in enumerate(("z0", "z1", "z2", "z3")):
        mean, sd = z_train[version].mean(0), z_train[version].std(0) + 1e-6
        x_train = jnp.asarray((z_train[version] - mean) / sd)
        x_test = jnp.asarray((z_test[version] - mean) / sd)
        for hidden, name in ((False, "linear"), (True, "nonlinear")):
            w = fit_probe(jax.random.fold_in(k_fit, n), x_train, label, hidden, 3000)
            estimate = LOW + (HIGH - LOW) * np.asarray(jax.nn.sigmoid(probe_logit(w, x_test)), float)
            out[f"{name}_{version}"] = 100 * (VAR_P - ((estimate - rate) ** 2).mean()) / ideal
    return out


# Costs of the removals and the aimed intervention

@jax.jit
def pin_forecast(p, z, read, goal):
    """Move every code until the log odds of the forecast for A reach the goal.

    Each of the 25 steps follows the local gradient and changes the log odds by about 1 at most. The
    displacement is close to the smallest one that reaches the goal, but not equal to it.
    """
    def forecast(z, read):
        return log_odds_wrong(p, z[None], read[None])[0]

    def newton_step(z, _):
        f, g = jax.vmap(jax.value_and_grad(forecast))(z, read)
        excess = jnp.clip(f - goal, -1.0, 1.0)
        return z - (excess / jnp.maximum((g ** 2).sum(-1), 1e-6))[:, None] * g, None

    return lax.scan(newton_step, z, None, length=25)[0]


def interventions(removal, k_episodes, k_removal, rng):
    """Forecasts, choices and losses after each removal and after the intervention aimed at the forecast."""
    p = removal.p
    ep = draw(k_episodes, e2.N_TEST)
    high = np.asarray(ep["high"])[:, 0]
    rate = true_rate(ep)
    z = removal.versions(ep, k_removal)

    def run(z):
        z = jnp.asarray(z)
        return {name: np.asarray(x, np.float64) for name, x in e2.outputs(p, p, z, z, ep).items()}

    def error(o):  # squared error of the forecast for A against the true error rate
        return ((1 - o["p_read"] - rate) ** 2).mean()

    o = run(z["z0"])
    r = 1 - o["p_read"]  # forecast probability that the read of A is wrong
    out = dict(
        forecast=-e2.contrast(o["p_read"], high),
        choice=e2.contrast(o["pi"], high),
        info_used=1e3 * (VAR_P - error(o)) / 3,
        var_forecast=r.var(),
        cov_forecast=((r - r.mean()) * (rate - MEAN_P)).mean(),
        bias=r.mean() - MEAN_P,
        delta_bound=1e3 * (e2.contrast(r, high) / 100) ** 2 / 12,
    )

    for version, name in (("z1", "first"), ("z2", "second"), ("z3", "complete")):
        q = run(z[version])
        d_brier = 1e3 * (q["L0"] - o["L0"]).mean()
        d_brier_a = 1e3 * (q["brierA"] - o["brierA"]).mean()
        out.update({
            f"{name}_forecast": -e2.contrast(q["p_read"], high),
            f"{name}_choice": e2.contrast(q["pi"], high),
            f"{name}_dBrier": d_brier,
            f"{name}_choice_cost": 1e3 * (e2.loss_after_check(q, o) - e2.loss_after_check(o, o)),
            f"{name}_beyond_constant": 1e3 * (error(q) - VAR_P) / 3,
            f"{name}_cost": 1e3 * (error(q) - error(o)) / 3 + d_brier - d_brier_a / 3,
            f"{name}_unequal": 1e3 * (q["decision"] - o["decision"]).mean(),
            f"{name}_other_targets": d_brier - d_brier_a / 3,
            f"{name}_dAcc": 100 * (q["acc0"] - o["acc0"]).mean(),
        })

    intact = jnp.asarray(z["z0"])
    f0 = log_odds_jit(p, intact, ep["read"])
    pinned = pin_forecast(p, intact, ep["read"], f0.mean())
    f1 = log_odds_jit(p, pinned, ep["read"])
    length = jnp.linalg.norm(pinned - intact, axis=1)
    q = run(np.asarray(pinned))
    noise = rng.normal(size=intact.shape)  # random displacement of the same length
    noise = noise / np.linalg.norm(noise, axis=1, keepdims=True) * np.asarray(length)[:, None]
    out.update(
        pinned_sd=float(f1.std() / f0.std()),
        pinned_forecast=-e2.contrast(q["p_read"], high),
        pinned_choice=e2.contrast(q["pi"], high),
        pinned_length=float(length.mean() / np.abs(removal.along(z["z0"])).mean()),
        pinned_random_choice=e2.contrast(run(np.asarray(intact) + noise)["pi"], high),
    )
    return out


def information_used(p, arch, risks, key):
    """Information about A in the forecasts when the networks are tested at other error rates."""
    high, offer_id = e2.balanced(e2.N_TEST)
    ep = e2.episodes_jit(key, len(offer_id), jnp.asarray(risks), high, offer_id)
    z = e2.encode_jit(p, ep["history"], arch)
    p_read = np.asarray(e2.outputs(p, p, z, z, ep)["p_read"], float)
    rate = true_rate(ep, *risks)
    return 1e3 * ((risks[1] - risks[0]) ** 2 / 4 - ((1 - p_read - rate) ** 2).mean()) / 3


def networks(worker=0, n_workers=1):
    rows = []
    jobs = [(a, arch, i) for a, arch in enumerate(e2.ARCHS) for i in range(e2.N_NETWORKS)]
    for a, arch, i in e2.share(jobs, worker, n_workers):
        p, partner = (e2.load(e2.REFERENCE, arch, j) for j in (i, (i + 1) % e2.N_NETWORKS))
        k = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED), 1000 * a + i), 16)
        row = dict(arch=arch, network=i, **covariation(p, p, arch, k[:3]))
        row.update({"composite_" + name: v for name, v in covariation(p, partner, arch, k[:3]).items()})
        removal = Removal(p, arch, k[3], k[4])
        row.update(probe_information(removal, k[5], k[6], k[7], k[11], k[12]))
        row.update(interventions(removal, k[10], k[13], np.random.default_rng(7000 + 100 * a + i)))
        for j, risks in enumerate(e2.NARROWER):
            key = jax.random.fold_in(jax.random.PRNGKey(SEED + 2 + j), 1000 * a + i)
            row["transfer_used_%g_%g" % risks] = information_used(p, arch, risks, key)
        rows.append({name: v if isinstance(v, (str, int)) else float(v) for name, v in row.items()})
        write_rows(f"followup_{worker}.csv", rows)
        print(arch, i, flush=True)


# Longer training

@partial(jax.jit, static_argnums=(2, 6))
def train_from(p, key, arch, selector_grad, risks, stretch, steps):
    """Training with random checks as in Experiment 2, from given weights and with a longer schedule."""
    def loss(p, t):
        k_episodes, k_check = jax.random.split(jax.random.fold_in(key, t))
        ep = e2.episodes(k_episodes, e2.BATCH, risks)
        return e2.loss_fn(p, ep, jax.random.uniform(k_check, (e2.BATCH,)), arch, 0.0, selector_grad)

    return e2.fit(loss, p, steps, stretch)[0]


def extra(worker=0, n_workers=1):
    """Two networks that had hardly learned about A trained further, and 24 new ones trained ten times as long."""
    rows = []
    jobs = [("weak", "MLP", 10), ("weak", "CNN", 16)] + [("long", arch, i) for i in range(8) for arch in e2.ARCHS]
    for what, arch, i in e2.share(jobs, worker, n_workers):
        key = jax.random.fold_in(jax.random.PRNGKey(SEED + 1), 1000 * e2.ARCHS.index(arch) + i)
        if what == "weak":
            risks = e2.WIDE
            p = train_from(e2.load("random_joint", arch, i), key, arch, 1.0, jnp.asarray(risks), 1.0, 2200)
        else:
            risks = (0.15, 0.25)
            k_init, k_train = jax.random.split(e2.network_key(arch, i))
            p = train_from(e2.init(k_init, arch), k_train, arch, 0.0, jnp.asarray(risks), 10.0, 22000)
        m = e2.measure(p, p, arch, jax.random.fold_in(key, 1), risks, risks)
        rows.append(dict(what=what, arch=arch, network=i, **{
            c: float(m[c]) for c in ("forecast", "choiceA", "choiceB", "dBrier0_A", "forecast_A", "dAcc0_A")}))
        print(what, arch, i, flush=True)
    write_rows(f"extra_{worker}.csv", rows)


def average(worker=0, n_workers=1):
    """Complete removal with means over 16 and over 256 random histories."""
    rows = []
    jobs = [(a, i) for i in range(4) for a in range(3)]
    for a, i in e2.share(jobs, worker, n_workers):
        arch = e2.ARCHS[a]
        p = e2.load(e2.REFERENCE, arch, i)
        k = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED + 9), 1000 * a + i), 3)
        ep = draw(k[0], e2.N_TEST)
        rate = true_rate(ep)
        for n in (16, 256):
            z = complete_removal(p, arch, ep["history"], k[1], n)
            r = 1 - np.asarray(e2.outputs(p, p, z, z, ep)["p_read"], float)
            rows.append(dict(
                arch=arch, network=i, histories=n,
                variance=1e3 * r.var() / 3,
                covariance=-2e3 * ((r - r.mean()) * (rate - MEAN_P)).mean() / 3,
                bias=1e3 * (r.mean() - MEAN_P) ** 2 / 3,
                beyond_constant=1e3 * (((r - rate) ** 2).mean() - VAR_P) / 3,
            ))
    write_rows(f"average_{worker}.csv", rows)


def write_rows(name, rows):
    with open(HERE / name, "w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    commands = {"networks": networks, "extra": extra, "average": average}
    if len(sys.argv) not in (2, 4) or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*map(int, sys.argv[2:]))
