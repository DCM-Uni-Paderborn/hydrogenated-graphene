"""Keep hosts 5 and 9 fixed while varying the rest of the bipartite graph."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from domains import geometry, write_csv
from model import CELL, REF
from spin import moments


def network():
    _, hosts, color, _, _, _, _, _ = geometry(10)
    xyz = np.loadtxt(REF / "geometries/10H.xyz", skiprows=2, usecols=(1, 2, 3))[:486]
    steps = np.array(list(product((-1, 0, 1), repeat=2)))
    distances = np.array([cdist(xyz, xyz + np.r_[v, 0]) for v in steps @ CELL])
    shift = steps[distances.argmin(axis=0)]
    bonds = (distances.min(0) < 1.8) & ~np.eye(486, dtype=bool)
    np.testing.assert_array_equal(bonds.sum(1), 3)
    np.testing.assert_array_equal(shift[bonds], -shift.transpose(1, 0, 2)[bonds])
    np.testing.assert_array_equal(color, [0] * 5 + [1] * 5)
    return hosts, bonds, shift


def graph(network, extras):
    hosts, bonds, shift = network
    ids = hosts[[4, 8, *extras]]
    keep = np.setdiff1d(np.arange(len(bonds)), ids)
    shell = bonds[ids][:, keep]
    np.testing.assert_array_equal(shell[:2].sum(1), 2)
    if np.any(shell.sum(0) > 1):
        raise ValueError("Shared nearest neighbors")
    ix = np.ix_(keep, keep)
    return -2.7 * bonds[ix], shift[ix], shell


def scan_mesh(net):
    # Dimensionless local spectral weight at zero energy. The spin sum is omitted.
    rows = []
    environments = list(product(range(4), [5, 6, 7, 9]))
    for extras in ([], *environments, [0, 1, 2, 3, 5, 6, 7, 9]):
        t, shift, shell = graph(net, extras)
        for mesh in (1, 4, 8):
            w = []
            for u, v in product(range(mesh), repeat=2):
                h = t * np.exp(2j * np.pi / mesh * (shift @ [u, v]))
                np.testing.assert_allclose(h, h.conj().T)
                pick = np.flatnonzero(shell[:2].any(0))
                eye = np.eye(len(t))
                k = []
                for eta in (0.1, 0.2):
                    g = np.linalg.solve(1j * eta * eye - h, eye[:, pick])
                    k.append(
                        shell[:2, pick]
                        @ (-eta * g[pick, np.arange(len(pick))].imag)
                        / 2
                    )
                w.append(k)
            for eta, values in zip((0.1, 0.2), np.mean(w, axis=0), strict=True):
                if not extras:
                    np.testing.assert_allclose(*values, atol=1.0e-10)
                rows.append(
                    {
                        "hosts": len(shell),
                        "extraA": extras[0] + 1 if len(shell) == 4 else 0,
                        "extraB": extras[1] + 1 if len(shell) == 4 else 0,
                        "mesh": mesh,
                        "eta": eta,
                        "w5": values[0],
                        "w9": values[1],
                    }
                )
    return rows


TWISTS = [(0, 0), (1, 0), (0, 1), (1, 1)]


def hubbard(net, extras, interaction=5.94, twist=(0, 0), window=None):
    from pyscf import fci

    t, shift, shell = graph(net, extras)
    t *= 1 - 2 * ((shift @ twist) % 2)
    np.testing.assert_array_equal(t, t.T)
    n = len(shell)
    m = n + 4 if window is None else window
    eps, u = np.linalg.eigh(t)
    lo = (len(t) - m) // 2
    hi = lo + m
    gap = min(eps[lo] - eps[lo - 1], eps[hi] - eps[hi - 1])
    if gap < 1e-6:
        raise ValueError("Degenerate boundary")
    a = u[:, lo:hi]
    rho = np.sum(u[:, :lo] ** 2, axis=1)
    h = np.diag(eps[lo:hi]) + interaction * (a.T * rho) @ a
    products = np.einsum("ni,nj->nij", a, a).reshape(len(a), -1)
    v = interaction * (products.T @ products).reshape((m,) * 4)
    solver = fci.direct_spin0.FCI()
    solver.conv_tol = 1.0e-11
    solver.max_cycle = 250
    solver.max_memory = 10000
    nel = (m // 2,) * 2
    e, vec = solver.kernel(h, v, m, nel)
    if not solver.converged:
        raise ValueError("Unconverged singlet")
    d, g = solver.make_rdm12(vec, m, nel)
    np.testing.assert_allclose(
        (h * d).sum() + 0.5 * (g * v).sum(), e, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(np.trace(d), m, atol=1e-9, rtol=0)
    s2 = (1 - m / 4) * np.trace(d) - 0.5 * np.einsum("prrp->", g)
    np.testing.assert_allclose(s2, 0, atol=1e-7)
    masks = np.vstack((shell, ~shell.any(0)))
    blocks = (masks @ products).reshape(n + 1, m, m)
    k, L = moments(d / 2, d / 2, g, blocks)
    np.testing.assert_allclose(L.sum(1), 0, atol=1e-8)
    q = np.einsum("nij,ji->n", blocks, 2 * d - d @ d)
    row = {
        "n": n,
        "extraA": extras[0] + 1 if n == 4 else 0,
        "extraB": extras[1] + 1 if n == 4 else 0,
        "m": m,
        "U": interaction,
        "energy_active": e,
        "S2": s2,
        "q5": q[0] / 2,
        "q9": q[1] / 2,
        "K59": k[0, 1],
        "Neff": q.sum(),
    }
    if any(twist) or window is not None:
        row.update(anti1=twist[0], anti2=twist[1], gap=gap)
    print(row, flush=True)
    return row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--mesh", action="store_true")
    group.add_argument("--twists", action="store_true")
    group.add_argument("--weak", action="store_true", help="All 16 graphs, U/|t|=1")
    group.add_argument(
        "--wide",
        type=int,
        choices=range(16),
        nargs="?",
        const=-1,
        help="All 14-orbital cases, or one zero-based task",
    )
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    net = network()
    if args.mesh:
        rows = scan_mesh(net)
    elif args.weak:
        rows = [
            hubbard(net, pair, interaction=2.7, twist=twist, window=8)
            for twist in TWISTS
            for pair in product(range(4), [5, 6, 7, 9])
        ]
    elif args.wide is not None:
        # A common window must include complete degenerate shells for all twists.
        cases = list(product(TWISTS, [2, 3], [6, 9]))
        if args.wide != -1:
            cases = [cases[args.wide]]
        rows = [hubbard(net, [a, b], twist=twist, window=14) for twist, a, b in cases]
    elif args.twists:
        rows = [
            hubbard(net, pair, twist=twist)
            for twist in TWISTS[1:]
            for pair in product(range(4), [5, 6, 7, 9])
        ]
    else:
        rows = [hubbard(net, [])]
        np.testing.assert_allclose(rows[0]["q5"], rows[0]["q9"], atol=1e-8)
        rows.extend(hubbard(net, pair) for pair in product(range(4), [5, 6, 7, 9]))
        rows.append(hubbard(net, [0, 1, 2, 3, 5, 6, 7, 9]))
    write_csv(args.output, rows)
