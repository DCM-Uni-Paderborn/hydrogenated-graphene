"""Test the one-sided Mulliken contraction against the original notebook."""

import numpy as np

from analyze import CENTERS
from domains import HERE, moments
from matito import SS_cor, SS_loc


def notebook(P, ds, gs):
    # The notebook uses the AO basis only through C.T S I_A C. Reproduce
    # these unsymmetrized blocks exactly in a smaller basis with a complement.
    m = P.shape[1]
    r = len(P)
    C = np.tile(np.eye(m), (r, 1))
    B = np.hstack(P)
    S = B.T @ B + np.eye(m * r) - C @ C.T / r
    np.testing.assert_allclose(C.T @ S, B, atol=1e-13, rtol=0)
    out = np.empty((r, r))
    for i, j in zip(*np.triu_indices(r), strict=True):
        ii = list(range(i * m, (i + 1) * m))
        jj = list(range(j * m, (j + 1) * m))
        x = SS_loc(ii, *ds, *gs, C, S) if i == j else SS_cor(ii, jj, *ds, *gs, C, S)
        out[i, j] = out[j, i] = x
    return out


def original(n, p, ds, gs, g):
    """Use the archived AO ranges, not neighbor lists inferred from geometry."""
    labels = np.repeat(np.arange(486 + n), [29] * 486 + [14] * n)
    cases = ["spin_analysis_H", "spin_analysis_H_C", CENTERS] if n == 4 else [CENTERS]
    result = []
    for run in cases:
        mask = np.zeros((n, len(p)), bool)
        lines = (HERE / "inputs" / f"{n}H_{run}.dat").read_text().splitlines()
        assert len(lines) == n
        for site, line in enumerate(lines):
            for token in line.split():
                lo, hi = map(int, token.split(".."))
                atom = labels[lo - 1]
                np.testing.assert_array_equal(
                    np.flatnonzero(labels == atom), np.arange(lo - 1, hi)
                )
                mask[site, atom] = True
        assert np.all(mask.sum(0) <= 1)
        blocks = np.einsum("xa,aij->xij", mask, p)
        blocks = np.concatenate([blocks, [np.eye(p.shape[1]) - blocks.sum(0)]])
        _, local = moments(*ds, g, blocks, dual=True)
        other = notebook(blocks, ds, gs)
        np.testing.assert_allclose(local, other, rtol=0, atol=1.0e-7)
        s2 = len(g) - len(g) ** 2 / 4 - np.einsum("pqqp", g) / 2
        np.testing.assert_allclose(other.sum(), s2, atol=1.0e-7, rtol=0)
        for i, j in zip(*np.triu_indices(n), strict=True):
            result.append(
                {
                    "partition": run,
                    "i": i + 1,
                    "j": j + 1,
                    "replay": other[i, j],
                    "L": local[i, j],
                }
            )
        print(run, "notebook diff", abs(local - other).max())
    return result
