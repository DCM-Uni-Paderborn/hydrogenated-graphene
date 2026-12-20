"""Two low roots at fixed 10H potential in the same selected determinant space."""

import argparse
from pathlib import Path

import numpy as np
from pyscf.fci import selected_ci, spin_op


def roots(source):
    with np.load(source) as state:
        h, v, strings = (state[k] for k in ("h1", "eri", "strings"))
        ref = float(state["energy"])
        ref_spin = float(state["spin_square"])
        assert state["determinants"] == len(strings) ** 2
        assert state["tau"] == 5e-5 and len(h) == 20
    n, ne = len(h), (10, 10)
    space = (strings, strings)
    # Include both spin-interchange parities rather than only a paired reference.
    i, j = (np.flatnonzero(strings == s).item() for s in (1023, 1535))
    guess = np.zeros((2, len(strings), len(strings)))
    guess[0, i, i] = 1
    guess[1, j, i] = 1
    solver = selected_ci.SelectedCI()
    energies, vecs = selected_ci.kernel_fixed_space(
        solver,
        h,
        v,
        n,
        ne,
        space,
        ci0=selected_ci._as_SCIvector(guess, space),
        nroots=2,
        tol=1e-13,
        max_cycle=250,
        max_space=24,
        davidson_only=True,
        verbose=4,
    )
    if not np.all(solver.converged):
        raise ValueError("Check convergence of both projected eigenvectors")
    np.testing.assert_allclose(np.vdot(*vecs), 0, atol=1e-8)
    heff = solver.absorb_h1e(h, v, n, ne, 0.5)
    results = []
    for e, c in zip(energies, vecs, strict=True):
        np.testing.assert_allclose(np.linalg.norm(c), 1, atol=1e-9, rtol=0)
        hc = np.asarray(solver.contract_2e(heff, c, n, ne))
        residual = np.linalg.norm(hc - e * np.asarray(c))
        ds, gs = solver.make_rdm12s(c, n, ne)
        s2 = spin_op.spin_square_general(*ds, *gs, np.eye(n))[0]
        aa, ab, bb = gs
        g = aa + bb + ab + ab.transpose(2, 3, 0, 1)
        np.testing.assert_allclose(
            (h * sum(ds)).sum() + (v * g).sum() / 2, e, atol=1e-8, rtol=0
        )
        if not residual < 1e-6 or not np.isfinite(s2):
            raise ValueError("Invalid projected eigenstate")
        print("Energy, spin square, projected residual", e, s2, residual)
        results.append([e, s2, residual])
    np.testing.assert_allclose(results[0][:2], [ref, ref_spin], atol=1e-6, rtol=0)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = roots(args.source)
    with args.output.open("x") as stream:
        np.savetxt(
            stream,
            result,
            delimiter=",",
            header="energy_ha,S2,residual_ha",
            comments="",
            fmt="%.14g",
        )
