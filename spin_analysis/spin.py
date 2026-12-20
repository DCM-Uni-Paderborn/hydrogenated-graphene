"""Local spin and spin correlations from real collinear active-space RDMs.

PySCF ordering: gamma[p,q,r,s] = sum_ab <p_a^+ r_b^+ s_b q_a>.
da and db are the active spin 1-RDMs, both in the same spatial orbital basis.
All spin matrices use hbar=1. No PySCF or solver dependency.
"""

import numpy as np


def project(coeff, groups, overlap=None, scheme="lowdin"):
    """Return one orbital-space weight matrix per (disjoint) AO group.

    Coefficients must be S-orthonormal. A residual group makes the set complete.
    For Mulliken use the one-sided population convention C.T S I_A C.
    """
    c = np.asarray(coeff)
    if np.iscomplexobj(c) or c.ndim != 2:
        raise ValueError("Expected real spatial orbitals")
    if scheme not in ("lowdin", "mulliken"):
        raise ValueError("Unknown population analysis")
    if overlap is None:
        left = right = c
    else:
        s = np.asarray(overlap)
        if np.iscomplexobj(s) or not np.allclose(s, s.T):
            raise ValueError("Expected real symmetric overlap")
        if scheme == "lowdin":
            e, v = np.linalg.eigh(s)
            if np.min(e) <= 0:
                raise ValueError("Singular AO overlap")
            left = right = v @ (np.sqrt(e)[:, None] * (v.T @ c))
        else:
            left, right = s @ c, c
    weights = np.asarray(groups)
    if (
        weights.ndim != 2
        or weights.shape[1] != len(c)
        or not np.all((weights == 0) | (weights == 1))
        or not np.all(weights.sum(axis=0) == 1)
    ):
        raise ValueError(
            "AO groups must form a partition, including the residual if needed"
        )
    blocks = np.array([left[a].T @ right[a] for a in weights.astype(bool)])
    np.testing.assert_allclose(blocks.sum(axis=0), np.eye(c.shape[1]), atol=2.0e-8)
    return blocks


def _trace(p, d):
    return np.einsum("aij,ji->a", p, d)


def _exchange(p, d):
    pd = p @ d
    return np.einsum("aij,bji->ab", pd, pd)


def moments(da, db, gamma, pa, *, dual=False):
    """Cumulant contribution and Mayer--Matito spin partition (not raw moments).

    pa includes the active block only. Inactive closed shells cancel here.
    dual pairs a one-sided Mulliken weight with its transpose (archive convention).
    """
    if any(np.iscomplexobj(x) for x in (da, db, gamma, pa)):
        raise ValueError("Only real collinear RDMs are supported")
    d = da + db
    m = da - db
    n = len(d)
    if gamma.shape != (n,) * 4 or pa.shape[1:] != (n, n):
        raise ValueError("Incompatible active space")
    for mat in (da, db):
        np.testing.assert_allclose(mat, mat.T, atol=1.0e-8)
    np.testing.assert_allclose(
        np.einsum("pqrr->pq", gamma), (np.trace(d) - 1) * d, atol=1.0e-7
    )
    # Subtract the spin-resolved Wick products before contracting Pauli matrices.
    lam = gamma - np.einsum("pq,rs->pqrs", d, d)
    for spin in (da, db):
        lam += np.einsum("ps,rq->pqrs", spin, spin)
    kernel = -0.25 * lam - 0.5 * lam.swapaxes(1, 3)
    flat = pa.reshape(len(pa), n * n)
    right = pa.transpose(0, 2, 1).reshape(len(pa), n * n) if dual else flat
    cumulant = flat @ kernel.reshape(n * n, n * n) @ right.T
    pol = _trace(pa, m)
    local = cumulant + 0.5 * _exchange(pa, m) + 0.25 * np.outer(pol, pol)
    local += np.diag(0.75 * _trace(pa, d - da @ da - db @ db))
    return cumulant, local


def analyze(da, db, gamma, active, core, groups, overlap=None):
    """Return raw, connected two-body and Mayer--Matito matrices.

    The first is the physical <S_A.S_B> for disjoint orthogonal domains.
    core contains ALL doubly occupied inactive spatial orbitals (possibly zero).
    """
    coeff = np.column_stack((active, core))
    p = project(coeff, groups, overlap)
    n = len(da)
    pa = p[:, :n, :n]
    connected, local = moments(da, db, gamma, pa)
    d = 2 * np.eye(coeff.shape[1])
    d[:n, :n] = da + db
    m = da - db
    pol = _trace(pa, m)
    raw = connected + np.diag(0.75 * _trace(p, d)) - 0.375 * _exchange(p, d)
    raw += 0.125 * _exchange(pa, m) + 0.25 * np.outer(pol, pol)
    for a in (raw, connected, local):
        np.testing.assert_allclose(a, a.T, atol=2.0e-8)
    np.testing.assert_allclose(raw.sum(), local.sum(), atol=2.0e-8)
    return {"raw": raw, "cumulant": connected, "local": local}


def single_occupancy(d, gamma):
    """Probability of exactly one electron in each orthonormal active orbital."""
    return np.diag(d) - np.einsum("iiii->i", gamma)
