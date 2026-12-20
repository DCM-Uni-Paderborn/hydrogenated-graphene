"""Reconstruct the archived half-filled pi model. No dependency on repository code."""

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "analysis"
CELL = 38.366307 * np.array([[1.0, 0.0], [0.5, np.sqrt(0.75)]])


def geometry(n):
    rows = (REF / "geometries" / f"{n}H.xyz").read_text().splitlines()
    atoms = [row.split() for row in rows[2:] if row.strip()]
    if int(rows[0]) != len(atoms) or len(atoms) != 486 + n:
        raise ValueError("Unexpected atom count")
    if any(
        (row[0] != "C" if i < 486 else not row[0].startswith("H"))
        for i, row in enumerate(atoms)
    ):
        raise ValueError("Expected C atoms followed by H")
    xyz = np.array([a[1:4] for a in atoms], float)
    # Replicas of the primitive rhombus, with no wrap across vacuum.
    xy = ((xyz[:, :2] @ np.linalg.inv(CELL)) % 1.0) @ CELL
    shifts = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ CELL
    rxy = np.minimum.reduce([cdist(xy[:486], xy + v) for v in shifts])
    dist = np.hypot(rxy, xyz[:486, 2, None] - xyz[:, 2])
    carbon = dist[:, :486]
    bonds = (carbon < 1.8) & (carbon > 0.1)
    if not np.all(bonds.sum(axis=1) == 3):
        raise ValueError("Invalid graphene coordination")
    level = shortest_path(csr_matrix(bonds), directed=False, indices=0, unweighted=True)
    colors = level.astype(int) % 2
    if not np.isfinite(level).all() or np.any((colors[:, None] == colors)[bonds]):
        raise ValueError("Not a connected bipartite graph")
    sites = dist[:, 486:].argmin(axis=0)
    if len(set(sites)) != n or np.max(dist[sites, 486 + np.arange(n)]) > 1.3:
        raise ValueError("Unexpected C-H bonds")
    keep = np.setdiff1d(np.arange(486), sites)
    h = np.where(bonds, -2.7 * np.exp(-3.37 * (carbon / 1.42 - 1.0)), 0.0)
    h = h[np.ix_(keep, keep)]
    # Select the closest eligible defect, with a deterministic tie break.
    radii = rxy[np.ix_(sites, keep)]
    eligible = colors[sites, None] != colors[keep]
    owner = np.where(eligible, radii, np.inf).argmin(axis=0)
    old = np.full(486, -1, int)
    lines = (REF / "spin_centers" / f"{n}H_domains.dat").read_text().splitlines()
    for k, line in enumerate(lines):
        ranges = [tuple(map(int, item.split(".."))) for item in line.split()]
        for lo, hi in ranges[1:]:
            carbon_id = (lo - 1) // 29
            if (lo, hi) != (29 * carbon_id + 1, 29 * carbon_id + 29) or old[
                carbon_id
            ] != -1:
                raise ValueError("Invalid archived AO domain")
            old[carbon_id] = k
        if old[sites[k]] != k:
            raise ValueError("Defect order mismatch")
    if (old < 0).any() or not eligible[old[keep], np.arange(len(keep))].all():
        raise ValueError("Incomplete or inconsistent archive")
    return (
        h,
        sites,
        colors[sites],
        keep,
        old[keep],
        owner,
        radii,
        bonds[np.ix_(sites, keep)],
    )


def solve(n):
    from pyscf import fci

    h, *_ = geometry(n)
    m = n + 4
    eps, u = np.linalg.eigh(h)
    first = (len(h) - m) // 2
    core = u[:, :first]
    act = u[:, first : first + m]
    # Frozen doubly occupied orbitals contribute U times the per-spin density.
    interaction = 2.2 * 2.7
    h1 = (
        np.diag(eps[first : first + m])
        + interaction * (act.T * np.sum(core**2, axis=1)) @ act
    )
    products = (act[:, :, None] * act[:, None, :]).reshape(len(h), -1)
    h2 = (interaction * (products.T @ products)).reshape((m,) * 4)
    ci = fci.direct_spin0.FCI()
    ci.conv_tol = 1.0e-11
    ci.max_cycle = 250
    ci.max_memory = 10000
    nel = (m // 2,) * 2
    energy, vec = ci.kernel(h1, h2, m, nel)
    if not ci.converged:
        raise RuntimeError("FCI did not converge")
    da, db = ci.make_rdm1s(vec, m, nel)
    d, gamma = ci.make_rdm12(vec, m, nel)
    np.testing.assert_allclose(d, da + db, atol=1.0e-9)
    print(
        n,
        "H active energy (eV, core constant omitted)",
        energy,
        "occupations",
        np.linalg.eigvalsh(d)[::-1],
        flush=True,
    )
    dest = ROOT / "model_data"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / f"{n}H.npz", active=act, core=core, da=da, db=db, gamma=gamma
    )


if __name__ == "__main__":
    from pyscf import lib

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("counts", nargs="*", type=int, default=[4, 10])
    print("PySCF threads", lib.num_threads(), flush=True)
    for count in args.parse_args().counts:
        if count not in (4, 10):
            args.error("Only 4 and 10 H atoms are supported")
        solve(count)
