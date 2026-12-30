"""Tests of the trained networks and the result tables. Writes nothing.

    python check.py
"""
from evaluate import *
from summarize import read_csv


def check_tables():
    rows = [r for r in read_csv(RESULTS / "criteria.csv") if r["mode"] == "erase_A"]
    planned = [r for r in rows if r["phase"] == "first" and r["transfer"] == "0"]
    assert sum(int(r["collapsed_runs"]) for r in planned) == 15
    assert not any(r["all_primary"] == "True" for r in planned)
    for r in read_csv(RESULTS / "forecast_loss.csv"):
        if r["metric"] != "empirical":
            continue
        tested = read_csv(RESULTS / f"balanced_{r['arch']}_{r['run']}.csv")
        for mode, column in (("intact", "intact"), ("erase_A", "ablated")):
            row = next(t for t in tested if t["mode"] == mode and t["transfer"] == r["transfer"])
            assert abs(float(row["brier_pre_A"]) - float(r[column])) < 2e-6
    print("Tables agree. 15 of 24 networks locked in. No architecture met the planned criteria.")


def check_encoders():
    for arch in ARCHS:
        for run in range(RUNS):
            first, continued = load(arch, run).state_dict(), load(arch, run, "balanced").state_dict()
            assert all(torch.equal(first[k], continued[k]) for k in first if k.startswith(("emb.", "net.")))
    print("The continuation left all 24 encoders unchanged.")


@torch.no_grad()
def check_origin_of_errors():
    """Explain every error by a changed world instead of a faulty memory or input. The reads and
    targets stay the same, so the networks must respond in the same way."""
    for arch in ARCHS:
        for run in range(RUNS):
            net = load(arch, run, "balanced")
            torch.manual_seed(397000 + run)
            ep = generate(768, True)
            reads, targets = ep.history[:, :, :3], ep.history[:, :, 3:]
            memory = write(torch.zeros_like(reads), reads, 1.0)
            other = ep._replace(history=torch.cat([memory, memory * (reads * targets)], 2))
            z, z2 = net.encode(ep.history), net.encode(other.history)
            assert torch.equal(net.select(z, ep.offer), net.select(z2, other.offer))
            assert torch.equal(net.forecast(z, ep), net.forecast(z2, other))
            for k in (0, 1):
                assert torch.equal(net.revised(z, ep, k), net.revised(z2, other, k))
    print("Forecasts and choices do not depend on where the errors come from (24 networks, 768 episodes each).")


if __name__ == "__main__":
    check_tables()
    check_encoders()
    check_origin_of_errors()
