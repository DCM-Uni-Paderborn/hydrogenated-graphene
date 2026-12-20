"""Independent checks for a completed CP2K run or its fixed-H SCI results.

Use the project checkout with the embedding analysis directory
on PYTHONPATH. No source data are modified.
"""

import argparse
import hashlib
import re
from math import comb
from pathlib import Path

import numpy as np

from domains import analyze, geometry, moments, regions, write_csv
from notebook_check import original
from pair_tests import report


def close(a, b, tol):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol, equal_nan=False)


def embedding_steps(log):
    """Iteration, total energy and printed change for the direct density mixer."""
    return re.findall(
        r"^\s*(\d+)\s+P_Mix\s+\S+\s+\S+\s+(\S+)\s+(\S+)", log, re.MULTILINE
    )


def periodic(log, n, m=None):
    if m is None:
        m = n + 4
    if (n, m) not in ((4, 8), (10, 14), (10, 20)):
        raise ValueError("Unexpected cell and active window")
    if not all(
        token in log
        for token in (
            "SCF run converged in",
            "rs-DFT embedding run converged in",
            "PROGRAM ENDED AT",
        )
    ):
        raise ValueError("Missing completion markers")
    scf = re.findall(
        r"^\s*(\d+)\s+Broy\./Diag\.\s+\S+\s+\S+\s+(\S+)", log, re.MULTILINE
    )
    if not scf or not (0 <= float(scf[-1][1]) <= 1e-7):
        raise ValueError("SCF threshold")
    it = embedding_steps(log)
    if len(it) < 2 or not (
        abs(float(it[-1][2])) <= 1e-6
        and abs(float(it[-1][1]) - float(it[-2][1])) <= 1.0001e-6
    ):
        raise ValueError("Embedding threshold")
    total = float(re.findall(r"Total rs-DFT energy:\s+(\S+)", log)[-1])
    close(total, float(it[-1][1]), 1e-8)

    def table(header):
        return np.fromstring(log.split(header)[-1].split("\n\n")[0], sep=" ")

    first = (1944 + n - m) // 2 + 1
    np.testing.assert_array_equal(
        table("Active Orbital Indices for spin  1"), np.arange(first, first + m)
    )
    occ = table("Natural orbitals occupation numbers for spin  1")
    if len(occ) != m:
        raise ValueError("Missing CP2K occupations")
    print("SCF and embedding steps", scf[-1], it[-1], "total", total)
    return total, occ


def positivity(d, g):
    """Minimum eigenvalues of spin-summed particle, hole and fluctuation Grams."""
    m = len(d)
    eye = np.eye(m)
    holes = (
        g.transpose(1, 0, 3, 2)
        + 4 * np.einsum("pq,rs->pqrs", eye, eye)
        - 2 * np.einsum("ps,rq->pqrs", eye, eye)
        - 2 * np.einsum("pq,sr->pqrs", eye, d)
        - 2 * np.einsum("rs,qp->pqrs", eye, d)
        + np.einsum("ps,qr->pqrs", eye, d)
        + np.einsum("rq,sp->pqrs", eye, d)
    )
    fluct = (
        g.swapaxes(0, 1)
        + np.einsum("pr,qs->pqrs", eye, d)
        - np.einsum("qp,rs->pqrs", d, d)
    )

    def minimum(a):
        b = a.reshape(m * m, m * m)
        np.testing.assert_allclose(b, b.T, rtol=0, atol=1.0e-8)
        return float(np.linalg.eigvalsh(b)[0])

    mins = [minimum(a.transpose(0, 2, 1, 3)) for a in (g, holes)] + [minimum(fluct)]
    if not min(mins) >= -1.0e-7:
        raise ValueError(f"Negative two-particle Gram eigenvalue: {mins}")
    return mins, fluct


def check_update(src, log, f, fluct):
    """Compare final socket state and CP2K's *subsequent* potential update."""
    from pyscf import ao2mo
    from pyscf.tools import fcidump

    m = len(f["h1"])
    dump = fcidump.read(str(src / "active.fcidump"), verbose=False)
    if (dump["NORB"], dump["NELEC"], dump["MS2"]) != (m, m, 0):
        raise ValueError("Unexpected FCIDUMP sector")
    v = ao2mo.restore(1, dump["H2"], m)
    close(v, f["eri"], 1e-11)
    new_h = dump["H1"]
    new_inactive = dump["ECORE"]
    active = float(re.findall(r"\s+Active energy:\s+(\S+)", log)[-1])
    inactive = float(re.findall(r"\s+Inactive energy:\s+(\S+)", log)[-1])
    close(active, f["energy"], 1.0e-8)
    close(inactive, new_inactive, 1.0e-8)
    d = f["rdm1"]
    mixed = log.split("Active space density matrix for spin  1")[-1].split("\n\n")[0]
    printed = np.fromstring(mixed, sep=" ").reshape(m, m)
    close(d, printed, 2e-3)
    dh = new_h - f["h1"]
    drift = new_inactive - f["inactive"] + np.sum(d * dh)
    # Variance of the last one-body update, not of the entire Hamiltonian.
    var = np.einsum("pq,pqrs,rs", dh, fluct, dh)
    if not np.isfinite(var) or var < -1e-16:
        raise ValueError("Unphysical variance of the potential update")
    print(
        "Maximum mixed D discrepancy",
        abs(printed - d).max(),
        "last update max |dh|, fixed-state energy shift, standard deviation (Ha)",
        np.max(abs(dh)),
        drift,
        np.sqrt(max(0, var)),
    )
    if "tau" not in f:
        close(drift, 0, 2.0e-6)


def validate(f, ref_total=None, ref_occ=None):
    h, v, d, g = (f[k] for k in ("h1", "eri", "rdm1", "rdm2"))
    a, b = f["rdm1s"]
    m = len(h)
    if m not in (8, 14, 20) or not all(
        np.isfinite(x).all() for x in (h, v, d, g, a, b)
    ):
        raise ValueError("Not a 4H or 10H state")
    close(h, h.T, 1e-10)
    close(v, v.transpose(2, 3, 0, 1), 1e-10)
    close(v, v.swapaxes(0, 1), 1e-10)
    close(d, d.T, 1e-9)
    close(a + b, d, 1e-9)
    close([a.trace(), b.trace()], [m / 2, m / 2], 1e-8)
    close(g, g.transpose(2, 3, 0, 1), 1e-8)
    close(g, g.transpose(1, 0, 3, 2), 1e-8)
    close(np.einsum("pqrr->pq", g), (m - 1) * d, 1e-8)
    minima, fluct = positivity(d, g)
    print("Smallest particle, hole and density fluctuation eigenvalues", minima)
    spin = m - m * m / 4 - np.einsum("pqqp", g) / 2
    close(spin, f["spin_square"], 1e-8)
    sel = "tau" in f
    if not (
        abs(spin) < (0.05 if sel else 1e-7) and 0 <= f["projected_residual"] <= 1e-6
    ):
        raise ValueError("Spin or residual too large")
    if sel:
        aa, ab, bb = f["rdm2s"]
        close(aa + bb + ab + ab.transpose(2, 3, 0, 1), g, 1e-9)
        assert len(np.unique(f["strings"])) ** 2 == int(f["determinants"])
    else:
        assert int(f["determinants"]) == comb(m, m // 2) ** 2
        close(a, b, 1e-9)
        # Singlet SU(2) reconstruction is needed only for the notebook replay.
        aa = bb = (g - g.swapaxes(1, 3)) / 6
        ab = (2 * g + g.swapaxes(1, 3)) / 6
    close(np.einsum("pqrr->pq", aa), (m / 2 - 1) * a, 1e-7)
    close(np.einsum("pqrr->pq", ab), m / 2 * a, 1e-7)
    close(np.einsum("pprs->rs", ab), m / 2 * b, 1e-7)
    close(np.einsum("pqrr->pq", bb), (m / 2 - 1) * b, 1e-7)
    occ = np.linalg.eigvalsh(d)[::-1]
    if occ.min() < -1e-8 or occ.max() > 2 + 1e-8:
        raise ValueError("Unphysical occupation")
    e = np.sum(h * d) + 0.5 * np.sum(v * g)
    close(e, f["energy"], 1e-8)
    if ref_total is not None:
        close(e + f["inactive"], ref_total, 1e-7)
        close(occ, ref_occ, 2e-3)
    print(
        "State",
        int(f["determinants"]),
        "S2",
        spin,
        "residual",
        float(f["projected_residual"]),
        "frontier",
        occ[m // 2 - 1 : m // 2 + 1],
        "unpaired",
        np.sum(occ * (2 - occ)),
    )
    return (a, b), (aa, ab, bb), fluct


def independent(src, state, arrays, dest):
    """Reconstruct spin terms from the separate Ms=0 spin-resolved eigensolve."""
    with np.load(src / "roots.npz") as r:
        roots, other = r["zero"], r["one"]
        a, b = r["rdm1s"]
        aa, ab, bb = r["rdm2s"]
    n = len(a) - 4
    for spectrum in (roots, other):
        if not (
            np.all(np.isfinite(spectrum))
            and np.all(spectrum[:, 2] <= 1e-6)
            and np.all(np.diff(spectrum[:, 0]) >= 0)
        ):
            raise ValueError("Check root order and residuals")
    if other[0, 0] < roots[0, 0] - 1e-8:
        raise ValueError("Lower energy found for Ms=1")
    close(roots[0, 1], 0, 1e-7)
    if n == 4:
        close(roots[1, 0], other[0, 0], 1e-9)
        close([roots[1, 1], other[0, 1]], [2, 2], 1e-8)
    g = aa + bb + ab + ab.transpose(2, 3, 0, 1)
    e = np.sum((a + b) * state["h1"]) + np.sum(g * state["eri"]) / 2
    close(e, roots[0, 0], 1e-9)
    close(e, state["energy"], 1e-8)
    close(a + b, state["rdm1"], 1e-4)
    close(g, state["rdm2"], 1e-4)
    p = arrays["P"]
    _, trial = analyze(n, p, a + b, (a, b, g, roots[0, 1]))
    diffs = []
    for key in regions(n)[1]:
        lkey = key + "_L"
        close(trial[lkey], arrays[lkey], 1e-4)
        diffs.append(abs(trial[lkey] - arrays[lkey]).max())
    cross = original(n, p, (a, b), (aa, ab, bb), g)
    print(
        "Fixed-potential Ms=1 shift (Ha)",
        other[0, 0] - roots[0, 0],
        "max differences in D, G, L",
        abs(a + b - state["rdm1"]).max(),
        abs(g - state["rdm2"]).max(),
        max(diffs),
        "notebook",
        max(abs(r["L"] - r["replay"]) for r in cross),
    )
    write_csv(dest / "independent.csv", cross)


def spatial_terms(n, arrays, ds, gamma, dest):
    """Split each geometric region by the sublattice of its nonhost carbons.

    The retained part contains the host-H unit and all carbons assigned to
    the same host under both rules. The incoming part contains the carbons
    that only the purely spatial rule assigns to that host.
    """
    _, _, color, keep, _, owner, _, _ = geometry(n)
    spatial = arrays["spatial_mask"][:n]
    keep_mask = spatial & arrays["corrected_mask"][:n]
    incoming = spatial & ~keep_mask
    np.testing.assert_array_equal(
        incoming[:, keep], spatial[:, keep] & (color[:, None] != color[owner])
    )
    split = np.stack((keep_mask, incoming), axis=1).reshape(2 * n, -1)
    np.testing.assert_array_equal(split.sum(0), 1)
    blocks = np.einsum("xa,aij->xij", split, arrays["P"])
    _, local = moments(*ds, gamma, blocks, dual=True)
    components = local.reshape(n, 2, n, 2).transpose(0, 2, 1, 3)
    close(components.sum((2, 3)), arrays["spatial_L"][:n, :n], 1e-10)
    result = []
    for i, j in zip(*np.triu_indices(n, 1), strict=True):
        rr, rx, xr, xx = components[i, j].ravel()
        result.append(
            {
                "i": i + 1,
                "j": j + 1,
                "same": int(color[i] == color[j]),
                "retained_retained": rr,
                "retained_incoming": rx,
                "incoming_retained": xr,
                "incoming_incoming": xx,
                "spatial": arrays["spatial_L"][i, j],
                "restricted": arrays["corrected_L"][i, j],
            }
        )
    write_csv(dest / "spatial_terms.csv", result)


def last_update(src, state, arrays):
    """One exact 4H diagonalization after the last density mixing step."""
    from pyscf import ao2mo
    from pyscf.tools import fcidump

    from root_check import diagonalize

    fd = fcidump.read(str(src / "active.fcidump"), verbose=False)
    roots, d, g, ds, _ = diagonalize(fd["H1"], ao2mo.restore(1, fd["H2"], 8), 0)
    close(roots[0, 1], 0, 1e-8)
    _, final = analyze(4, arrays["P"], d, (*ds, g, roots[0, 1]))
    delta = roots[0, 0] + fd["ECORE"] - state["energy"] - state["inactive"]
    err = max(abs(final[k + "_L"] - arrays[k + "_L"]).max() for k in regions(4)[1])
    print("After last potential update: delta E (Ha), max change in L", delta, err)
    close(delta, 0, 1e-6)
    close(err, 0, 1e-5)


def check_rows(arrays, gamma, s2, *, singlet):
    """Contract over all partners including the residual sheet, also for SCI."""
    d, p = arrays["D"], arrays["P"]
    n = len(p) - 486
    # Sum L_XY over Y before projecting onto X. The spin-dependent quadratic
    # terms cancel, leaving (1-N/4)D_pq - sum_r Gamma_prrq / 2.
    op = (1 - len(d) / 4) * d - 0.5 * np.einsum("prrq->pq", gamma)
    close(op.trace(), s2, 1e-8)
    atom = np.einsum("apq,pq->a", p, op)
    errors = []
    for key in regions(n)[1]:
        target = arrays[key + "_mask"] @ atom
        rows = arrays[key + "_L"].sum(1)
        close(rows, target, 1e-7)
        close(rows.sum(), s2, 1e-7)
        errors.append(np.max(abs(rows - target)))
    print("Largest general spin row-sum discrepancy", max(errors))
    if singlet:
        worst = max(
            np.max(abs(arrays[key + "_K"].sum(1) + 0.375 * arrays[key + "_q"]))
            for key in regions(n)[1]
        )
        print("Largest singlet row-sum discrepancy", worst)
        close(worst, 0, 1e-10 if n == 4 else 2e-6)


def verify(src, dest, state_file):
    thermal = None
    if (src / "periodic.txt").exists():
        log = (src / "periodic.txt").read_text()
        hashes = dict(
            line.split()[::-1]
            for line in (src / "source.sha256").read_text().splitlines()
        )
        for name in ("active.fcidump", "domains.npz", "state.npz"):
            if hashlib.sha256((src / name).read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f"Digest mismatch for {name}")
        thermal = np.loadtxt(src / "orbitals.csv", delimiter=",", skiprows=1)[:, 2]
    else:
        log = (src / "embedding.out").read_text()
    with (
        np.load(src / "domains.npz") as data,
        np.load(src / state_file) as state,
        np.load(src / "state.npz") as ref,
    ):
        p = data["P"]
        n, m = len(p) - 486, len(ref["rdm1"])
        total, occ = periodic(log, n, m)
        close(p.sum(0), np.eye(m), 2e-7)
        close(data["D"], ref["rdm1"], 1e-10)
        if state_file == "state.npz":
            ds, gs, fluct = validate(state, total, occ)
            check_update(src, log, state, fluct)
        else:
            validate(ref, total, occ)
            for k in ("h1", "eri", "inactive"):
                close(state[k], ref[k], 1e-13)
            ds, gs, _ = validate(state)
            print("Fixed H delta E (Ha)", float(state["energy"] - ref["energy"]))
        summary, arrays = analyze(
            n, p, state["rdm1"], (*ds, state["rdm2"], float(state["spin_square"]))
        )
        check_rows(
            arrays, state["rdm2"], state["spin_square"], singlet="tau" not in state
        )
        if state_file == "state.npz":
            for k, x in arrays.items():
                close(data[k], x, 1e-9)
        comparison = original(n, p, ds, gs, state["rdm2"])
        dest.mkdir(exist_ok=True, parents=True)
        write_csv(dest / "replay.csv", comparison)
        write_csv(dest / "domains.csv", summary)
        if state_file == "state.npz" and (src / "roots.npz").is_file():
            independent(src, state, arrays, dest)
        if state_file == "state.npz":
            spatial_terms(n, arrays, ds, state["rdm2"], dest)
            if n == 4:
                last_update(src, state, arrays)
        report(n, arrays, dest, thermal)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument(
        "--state",
        choices=["state.npz", "fixed_5e-05.npz", "fixed_5e-06.npz"],
        default="state.npz",
    )
    args = cli.parse_args()
    verify(args.source, args.dest, args.state)
