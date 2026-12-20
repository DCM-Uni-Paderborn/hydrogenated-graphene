"""Independent, spin-unrestricted root test for the *fixed* active Hamiltonian.

All energies are in hartree. Eigenvalue differences at a common embedding
potential are internal state diagnostics, not relaxed excitation energies.
"""

import argparse
from math import comb
from pathlib import Path

import numpy as np
from pyscf.fci import cistring, direct_spin1, spin_op
from scipy.linalg import eigh


def configuration_weights(c, n, d):
    """Canonical-orbital weights, with all spectators frozen only in the four labels."""
    m = n // 2
    c = np.asarray(c)
    if c.shape != (comb(n, m),) * 2:
        raise ValueError("Expected the complete Ms=0 basis")
    strings = cistring.make_strings(range(n), m)
    # Check the ordering of both spin strings against the full correlated density.
    prob = np.einsum("ij,ij->i", c, c) + np.einsum("ij,ij->j", c, c)
    occupied = (strings[:, None] >> np.arange(n)) & 1
    np.testing.assert_allclose(prob @ occupied, d.diagonal(), atol=1e-9, rtol=0)
    closed = (1 << m) - 1
    promoted = closed ^ (3 << (m - 1))
    idx = [cistring.str2addr(n, m, x) for x in (closed, promoted)]
    weights = c[np.ix_(idx, idx)] ** 2
    np.testing.assert_allclose(weights, weights.T, atol=1e-6, rtol=0)
    return {
        "frontier_weights": weights,
        "largest_weight": max(abs(c.min()), abs(c.max())) ** 2,
    }


def diagonalize(h, v, ms, *, configurations=None):
    n = len(h)
    ne = n // 2 + ms, n // 2 - ms
    solver = direct_spin1.FCI()
    size = comb(n, ne[0]) * comb(n, ne[1])
    if size <= 4900:
        order, dense = direct_spin1.pspace(h, v, n, ne, np=size)
        np.testing.assert_array_equal(order, np.arange(size))
        energies, columns = eigh(dense, subset_by_index=(0, 2), overwrite_a=True)
        roots = [x.reshape(comb(n, ne[0]), -1).copy() for x in columns.T]
    else:
        # Keep the 10H memory footprint small. Ms=1 can also contain higher spins.
        energy, c = solver.kernel(
            h, v, n, ne, tol=1.0e-13, max_cycle=250, davidson_only=True, max_memory=9000
        )
        if not solver.converged:
            raise ValueError("Davidson solve did not converge")
        energies, roots = [energy], [c]
    heff = solver.absorb_h1e(h, v, n, ne, 0.5)
    results = []
    for e, c in zip(energies, roots, strict=True):
        hc = np.asarray(solver.contract_2e(heff, c, n, ne))
        resid = np.linalg.norm(hc - e * np.asarray(c))
        s2 = solver.spin_square(c, n, ne)[0]
        if not np.isfinite(s2) or not resid <= 1e-6:
            raise ValueError("Check the fixed-potential eigenvector")
        print("Ms, dimension, energy, S2, residual", ms, size, e, s2, resid, flush=True)
        results.append((e, s2, resid))
    ds, gs = solver.make_rdm12s(roots[0], n, ne)
    spin = spin_op.spin_square_general(*ds, *gs, np.eye(n))[0]
    np.testing.assert_allclose(spin, results[0][1], atol=1e-8, rtol=0)
    d = sum(ds)
    g = gs[0] + gs[2] + gs[1] + gs[1].transpose(2, 3, 0, 1)
    np.testing.assert_allclose(
        (d * h).sum() + 0.5 * (g * v).sum(), energies[0], atol=1.0e-9, rtol=0
    )
    if configurations is not None:
        configurations.update(configuration_weights(roots[0], n, d))
    return np.array(results), d, g, ds, gs


def check(f):
    h, v = f["h1"], f["eri"]
    configurations = {}
    roots, d, g, ds, gs = diagonalize(h, v, 0, configurations=configurations)
    polarized = diagonalize(h, v, 1)[0]
    print("Fixed-potential Ms=1 minus Ms=0", polarized[0, 0] - roots[0, 0])
    print(
        "Independent - socket",
        roots[0, 0] - f["energy"],
        "max |D-Dref|, |G-Gref|",
        np.max(abs(d - f["rdm1"])),
        np.max(abs(g - f["rdm2"])),
    )
    if polarized[0, 0] < roots[0, 0] - 1.0e-8 or abs(roots[0, 1]) > 1.0e-7:
        raise ValueError("The spin-free roots do not support the singlet assignment")
    np.testing.assert_allclose(roots[0, 0], f["energy"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(d, f["rdm1"], rtol=0, atol=1e-4)
    np.testing.assert_allclose(g, f["rdm2"], rtol=0, atol=1e-4)
    if len(h) == 8:
        np.testing.assert_allclose(roots[1, 0], polarized[0, 0], atol=1.0e-9, rtol=0)
        np.testing.assert_allclose(
            [roots[1, 1], polarized[0, 1]], [2, 2], atol=1.0e-8, rtol=0
        )
    return {
        "zero": roots,
        "one": polarized,
        "rdm1s": np.asarray(ds),
        "rdm2s": np.asarray(gs),
        **configurations,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    folder = cli.parse_args().run
    log = (folder / "embedding.out").read_text()
    if not all(
        token in log
        for token in (
            "SCF run converged in",
            "rs-DFT embedding run converged in",
            "PROGRAM ENDED AT",
        )
    ):
        raise ValueError("Periodic calculation not complete")
    with np.load(folder / "state.npz") as state:
        if "tau" in state or len(state["rdm1"]) not in (8, 14):
            raise ValueError("Expected periodic FCI")
        results = check(state)
    with (folder / "roots.npz").open("xb") as out:
        np.savez_compressed(out, **results)
