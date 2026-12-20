"""10H (20,20) SCI control with the same CP2K potential update as (14,14)."""

import argparse
import re
from pathlib import Path

import numpy as np

import local_spin
from domains import analyze, coefficients
from embedding import check_positive, connect, socket_options
from selection import solve


def prepare(eri, nelec, args, sab=None):
    if nelec != (10, 10) or eri.shape != (20,) * 4 or sab is not None:
        raise ValueError("Expected restricted (20,20)")
    return lambda h: solve(h, eri, args.tau, args)


def collect(path):
    log = (path / "embedding.out").read_text()
    if not all(
        s in log
        for s in (
            "SCF run converged in",
            "rs-DFT embedding run converged in",
            "PROGRAM ENDED AT",
        )
    ):
        raise ValueError("Unfinished calculation")
    idx = re.search(r"Active Orbital Indices for spin +1\s+([\d\s]+)", log)
    if not idx or list(map(int, idx[1].split())) != list(range(968, 988)):
        raise ValueError("Wrong active window")
    total = float(re.findall(r"Total rs-DFT energy:\s+(\S+)", log)[-1])
    labels = np.repeat(np.arange(496), [29] * 486 + [14] * 10)
    c = coefficients(path / "orbitals.dat", labels, 20, first_mo=968)
    (overlap,) = path.glob("*-S_SPIN_1*.csr")
    p = local_spin.weights(c, local_spin.apply_overlap(overlap, c), labels)
    with np.load(path / "state.npz") as f:
        d, g = f["rdm1"], f["rdm2"]
        a, b = f["rdm1s"]
        np.testing.assert_allclose(a + b, d, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            np.sum(d * f["h1"]) + 0.5 * np.sum(g * f["eri"]) + f["inactive"],
            total,
            rtol=0,
            atol=1e-7,
        )
        if not (
            abs(f["spin_square"]) < 0.05
            and f["projected_residual"] <= 1e-6
            and abs(np.trace(d) - 20) < 1e-8
        ):
            raise ValueError("Invalid selected state")
        rows, record = analyze(10, p, d, (a, b, g, float(f["spin_square"])))
        for row in rows:
            tag = row["region"]
            local = record[tag + "_L"]
            print(tag, local[4, 8], local[1, 6], record[tag + "_q"][[4, 8]])
        print(
            "energy, spin, occupations", total, f["spin_square"], np.linalg.eigvalsh(d)
        )
    with (path / "domains.npz").open("xb") as out:
        np.savez_compressed(out, **record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    socket_options(cli)
    cli.set_defaults(spin_tol=0.05)
    cli.add_argument("--collect", type=Path)
    cli.add_argument("--tau", type=float, choices=(5e-5, 5e-6), default=5e-5)
    opts = cli.parse_args()
    check_positive(cli, opts)
    if opts.collect:
        collect(opts.collect)
    else:
        connect(opts, prepare)
