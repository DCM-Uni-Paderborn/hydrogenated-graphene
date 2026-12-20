"""Reproduce the two spin-zero SCI selections and check the same projected space.

Use PYTHONPATH pointing at the sibling CP2K socket client directory.
Fix the Hamiltonian of the last solver call, before the next potential update.
"""

import argparse
from pathlib import Path

import numpy as np
from embedding import Solution, check_positive, connect, socket_options, validate
from pyscf.fci import selected_ci, selected_ci_spin0, spin_op

THRESHOLDS = (5e-5, 5e-6)


def solve(h, v, tau, args):
    n = len(h)
    ne = n // 2, n // 2
    s = selected_ci_spin0.SCI()
    s.ci_coeff_cutoff = 5e-3
    s.select_cutoff = tau
    if n == 20 and getattr(args, "fixed", None):
        s.verbose = 4
    estimate, c = s.kernel(h, v, n, ne, tol=1e-10, max_cycle=150)
    if not s.converged:
        raise ValueError("SCI selection did not converge")
    np.testing.assert_array_equal(*c._strs)
    print("Selected determinants", c.size, flush=True)
    # Keep exactly the selected strings. The energy of the spin-zero
    # eigensolver need not equal the Rayleigh quotient to the requested tolerance.
    z = np.asarray(c)
    z = (z + z.T) / np.linalg.norm(z + z.T)
    guess = selected_ci._as_SCIvector(z, c._strs)
    q = selected_ci.SelectedCI()
    e, b = selected_ci.kernel_fixed_space(
        q,
        h,
        v,
        n,
        ne,
        c._strs,
        ci0=guess,
        tol=1e-14,
        max_cycle=250,
        davidson_only=True,
    )
    if not q.converged:
        raise ValueError("Final fixed-space solve did not converge")
    np.testing.assert_array_equal(b._strs[0], c._strs[0])
    np.testing.assert_array_equal(b._strs[1], c._strs[1])
    np.testing.assert_allclose(np.linalg.norm(b), 1.0, atol=1e-9, rtol=0)
    (a, d), (aa, ab, bb) = q.make_rdm12s(b, n, ne)
    gamma = aa + bb + ab + ab.transpose(2, 3, 0, 1)
    s2 = spin_op.spin_square_general(a, d, aa, ab, bb, np.eye(n))[0]
    heff = q.absorb_h1e(h, v, n, ne, 0.5)
    hc = np.asarray(q.contract_2e(heff, b, n, ne))
    residual = np.linalg.norm(hc - e * np.asarray(b))
    sol = Solution(e, a + d, gamma, b.size, s2, residual, (a, d))
    validate(sol, h, v, ne, args, f"SCI {tau:g}")
    extra = {
        "selection_energy": estimate,
        "tau": tau,
        "strings": b._strs[0],
        "rdm2s": np.asarray((aa, ab, bb)),
    }
    print(
        "Selection eigenvalue minus final variational energy (Ha)",
        estimate - e,
        flush=True,
    )
    return sol, extra


def prepare(eri, nelec, args, sab=None):
    if nelec != (7, 7) or eri.shape != (14,) * 4 or sab is not None:
        raise ValueError("Only 10H (14,14) for the historical SCI control")
    return lambda h: solve(h, eri, THRESHOLDS[0], args)


def fixed(source, args):
    record = source / "periodic.txt"
    log = (record if record.exists() else source / "embedding.out").read_text()
    if any(
        flag not in log
        for flag in (
            "SCF run converged in",
            "rs-DFT embedding run converged in",
            "PROGRAM ENDED AT",
        )
    ):
        raise ValueError("Incomplete embedding")
    with np.load(source / "state.npz") as f, np.load(source / "domains.npz") as regions:
        np.testing.assert_allclose(regions["D"], f["rdm1"], rtol=0, atol=1e-11)
        h, v, inactive, ref = (f[k] for k in ("h1", "eri", "inactive", "energy"))
        if len(h) == 20:
            if not (
                float(f["tau"]) == THRESHOLDS[0]
                and int(f["determinants"]) == len(f["strings"]) ** 2
                and float(f["projected_residual"]) < 1e-6
            ):
                raise ValueError("Unexpected (20,20) SCI reference")
            thresholds = THRESHOLDS[1:]
        elif (
            len(h) not in (8, 14)
            or int(f["determinants"]) != {8: 4900, 14: 11778624}[len(h)]
        ):
            raise ValueError("Unexpected FCI reference")
        else:
            thresholds = THRESHOLDS
        energy = np.sum(h * f["rdm1"]) + 0.5 * np.sum(v * f["rdm2"])
        np.testing.assert_allclose(energy, ref, rtol=0, atol=1e-8)
    for tau in thresholds:
        target = (args.dest or source) / f"fixed_{tau:.0e}.npz"
        if target.exists():
            raise FileExistsError(target)
        s, ex = solve(h, v, tau, args)
        if len(h) != 20 and s.energy < ref - 1e-8:
            raise ValueError("Energy below FCI, check spin sector and root")
        print("Fixed H delta E (Ha)", s.energy - ref, flush=True)
        with target.open("xb") as out:
            np.savez_compressed(
                out,
                h1=h,
                eri=v,
                inactive=inactive,
                energy=s.energy,
                determinants=s.size,
                spin_square=s.spin_square,
                projected_residual=s.residual,
                rdm1=s.rdm1,
                rdm2=s.rdm2,
                rdm1s=s.rdm1s,
                **ex,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    socket_options(parser)
    parser.set_defaults(spin_tol=0.05)
    parser.add_argument("--fixed", type=Path)
    parser.add_argument("--dest", type=Path, help="Output directory for fixed H")
    opt = parser.parse_args()
    check_positive(parser, opt)
    if opt.fixed:
        fixed(opt.fixed, opt)
    else:
        connect(opt, prepare)
