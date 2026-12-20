"""Symmetric orthogonalization for one periodic CP2K solution, without extra SCF."""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from domains import coefficients


def orthogonal_blocks(src, n):
    m = n + 4
    labels = np.repeat(np.arange(486 + n), [29] * 486 + [14] * n)
    c = coefficients(src / "orbitals.dat", labels, m)
    (path,) = src.glob("*-S_SPIN_1*.csr")
    fmt = [("start", "i4"), ("i", "i4"), ("j", "i4"), ("s", "f8"), ("end", "i4")]
    csr = np.memmap(path, dtype=fmt, mode="r")
    s = np.zeros((len(c), len(c)), order="F")
    for start in range(0, len(csr), 500000):
        part = csr[start : start + 500000]
        if not np.all(
            (part["start"] == 16)
            & (part["end"] == 16)
            & (part["i"] <= part["j"])
            & (part["i"] > 0)
            & (part["j"] <= len(c))
        ):
            raise ValueError("Invalid CP2K upper triangle")
        i, j = part["i"] - 1, part["j"] - 1
        s[i, j] = s[j, i] = part["s"]
    sc = s @ c
    one = np.array([sc[labels == k].T @ c[labels == k] for k in range(486 + n)])
    with np.load(src / "domains.npz") as original:
        np.testing.assert_allclose(one, original["P"], rtol=0, atol=1e-10)
    # Diagonalize the AO metric once. Only S^(1/2) C is needed.
    e, u = eigh(s, overwrite_a=True, driver="evd")
    if e[0] <= 0:
        raise ValueError("Overlap is not positive definite")
    t = u @ (np.sqrt(e)[:, None] * (u.T @ c))
    p = np.array([t[labels == k].T @ t[labels == k] for k in range(486 + n)])
    np.testing.assert_allclose(p.sum(0), np.eye(m), rtol=0, atol=1e-9)
    print(n, e[0], e[-1], np.max(abs(p.sum(0) - np.eye(m))), flush=True)
    return p


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    blocks = {f"H{n}": orthogonal_blocks(args.runs / f"{n}H", n) for n in (10, 4)}
    with args.output.open("xb") as f:
        np.savez_compressed(f, **blocks)
