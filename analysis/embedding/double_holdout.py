"""Predict each pair magnitude without fitting to any pair sharing either defect."""

import numpy as np


def residual_map(i, j, x):
    """The diagonal is the test target, all nonzero off-diagonals use disjoint pairs."""
    design = np.column_stack((np.ones(len(x)), x))
    residual = np.eye(len(x))
    for k, (a, b) in enumerate(zip(i, j, strict=True)):
        train = (i != a) & (j != a) & (i != b) & (j != b)
        if train.sum() != {20: 13, 25: 16, 12: 7, 16: 9}[len(x)]:
            raise ValueError("Unexpected number of disjoint 10H training pairs")
        if np.linalg.matrix_rank(design[train]) != 2:
            raise ValueError("Degenerate descriptor on the training set")
        residual[k, train] = -design[k] @ np.linalg.pinv(design[train])
    np.testing.assert_allclose(residual @ design, 0, atol=1e-10)
    return residual


def evaluate(i, j, same, spin, distance, qprod, mprod):
    """Run on a single 10H partition. Site labels can be zero- or one-based."""
    if len(set(zip(i, j, strict=True))) != 45 or len(i) != 45 or np.any(i >= j):
        raise ValueError("Expected 45 distinct ordered pairs i < j")
    if len(np.unique(np.r_[i, j])) != 10 or np.count_nonzero(same) != 20:
        raise ValueError("Expected 10 sites, 20 same- and 25 opposite-sublattice pairs")
    results = []
    for group in (1, 0):
        use = same == group
        y = abs(spin[use])
        for name, x in (("distance", distance), ("pbe", abs(mprod)), ("u", qprod)):
            r = residual_map(i[use], j[use], x[use])
            results.append(
                dict(same=group, count=len(y), descriptor=name, mae=np.mean(abs(r @ y)))
            )
    return results


def equal_shell(i, j, same, spin, distance, qprod, mprod, counts):
    """Withhold both endpoints after restricting to equal first-shell sizes."""
    # The two adjacent hosts have two free neighbors instead of three.
    counts = np.asarray(counts)
    np.testing.assert_array_equal(np.flatnonzero(counts == 4) + 1, [5, 9])
    np.testing.assert_array_equal(np.sort(counts), [4, 4] + [5] * 8)
    i, j = np.asarray(i, int) - 1, np.asarray(j, int) - 1
    if set(zip(i, j, strict=True)) != set(zip(*np.triu_indices(10, 1), strict=True)):
        raise ValueError("Expected the 45 one-based 10H pairs")
    keep = (counts[i] == 5) & (counts[j] == 5)
    results = []
    for group, expected in ((1, 12), (0, 16)):
        use = keep & (same == group)
        if use.sum() != expected:
            raise ValueError("Check sublattice classes of the eight five-atom regions")
        y = abs(spin[use])
        a = residual_map(i[use], j[use], qprod[use])
        for label, x in (("distance", distance), ("pbe", abs(mprod))):
            b = residual_map(i[use], j[use], x[use])
            results.append(
                {
                    "same": group,
                    "count": expected,
                    "alternative": label,
                    "mae_q": np.mean(abs(a @ y)),
                    "mae_alternative": np.mean(abs(b @ y)),
                }
            )
    return results
