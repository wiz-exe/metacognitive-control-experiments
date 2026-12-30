"""Training and evaluation of the 288 networks of Experiment 3.

    python experiment3.py train [worker n_workers]
    python experiment3.py evaluate

Every batch has two independent draws of the check, one for the loss of the predictor and one for the
update of the selector. Each draw follows either the choice probabilities of the network or a fair
coin, which gives four cells. Only the loss of the predictor trains the encoder. Task, networks and
measures come from ../experiment2/experiment2.py.

train writes params/<cell>__<arch>__<network>.npz and skips files that exist. evaluate writes
lock_in.csv.
"""
import csv
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import lax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment2"))
import experiment2 as e2

PARAMS = HERE / "params"
SEED = 20270101
# 1 if the checks are the network's own, for the predictor and for the selector
CELLS = {"self_self": (1.0, 1.0), "self_random": (1.0, 0.0),
         "random_self": (0.0, 1.0), "random_random": (0.0, 0.0)}
COLUMNS = ("mean_pi", "forecast", "choiceA", "choiceB", "brier0", "validA", "validB")


def loss_fn(p, ep, u, arch, own_for_predictor, own_for_selector):
    z = e2.encode(p, ep["history"], arch)
    p_a = 0.1 + 0.8 * jax.nn.sigmoid(e2.select(p, lax.stop_gradient(z), ep["offer"]))

    def loss_after(p, z, check_a):
        fb = e2.feedback(ep, check_a, ep["valid"][:, 0], ep["valid"][:, 1])
        return e2.brier(e2.predict(p, z, ep["read"], fb), ep["target"])

    own = lax.stop_gradient(p_a)
    for_predictor = u[0] < jnp.where(own_for_predictor == 1, own, 0.5)
    for_selector = u[1] < jnp.where(own_for_selector == 1, own, 0.5)

    before = e2.brier(e2.predict(p, z, ep["read"], jnp.zeros((z.shape[0], 4))), ep["target"])
    after = loss_after(p, z, for_predictor)

    frozen = jax.tree_util.tree_map(lax.stop_gradient, p)
    gain = lax.stop_gradient(before) - loss_after(frozen, lax.stop_gradient(z), for_selector)
    p_chosen = jnp.where(for_selector, p_a, 1 - p_a)
    policy = -(jnp.where(own_for_selector == 1, jnp.log(p_chosen), 2 * p_chosen) * gain).mean()
    return (before + after).mean() + policy, jnp.stack([p_a.mean(), before.mean(), after.mean()])


@partial(jax.jit, static_argnums=1)
def train_network(key, arch, own_for_predictor, own_for_selector):
    k_init, k_train = jax.random.split(key)
    risks = jnp.asarray(e2.WIDE)

    def loss(p, t):
        k_episodes, k_checks = jax.random.split(jax.random.fold_in(k_train, t))
        ep = e2.episodes(k_episodes, e2.BATCH, risks)
        u = jax.random.uniform(k_checks, (2, e2.BATCH))
        return loss_fn(p, ep, u, arch, own_for_predictor, own_for_selector)

    return e2.fit(loss, e2.init(k_init, arch), e2.STEPS)


def param_path(cell, arch, i):
    return PARAMS / f"{cell}__{arch}__{i:02d}.npz"


def train(worker=0, n_workers=1):
    PARAMS.mkdir(exist_ok=True)
    jobs = [(cell, arch, i) for i in range(e2.N_NETWORKS) for cell in CELLS for arch in e2.ARCHS]
    for cell, arch, i in e2.share(jobs, worker, n_workers):
        if param_path(cell, arch, i).exists():
            continue
        # The seed fixes initial weights and episodes of network i in all four cells
        p, logs = train_network(e2.network_key(arch, i, SEED), arch, *CELLS[cell])
        e2.save_params(param_path(cell, arch, i), p, logs)
        print(cell, arch, i, flush=True)


def evaluate():
    rows = []
    for a, arch in enumerate(e2.ARCHS):
        for i in range(e2.N_NETWORKS):
            key = jax.random.fold_in(jax.random.PRNGKey(SEED + 5), 1000 * a + i)
            for cell in CELLS:
                p = e2.load_params(param_path(cell, arch, i))
                m = e2.measure(p, p, arch, key, e2.WIDE, e2.WIDE)
                rows.append(dict(cell=cell, arch=arch, network=i, **{c: float(m[c]) for c in COLUMNS}))
    with open(HERE / "lock_in.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    commands = {"train": train, "evaluate": evaluate}
    if len(sys.argv) not in (2, 4) or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*map(int, sys.argv[2:]))
