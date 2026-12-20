"""Analyze the pre-6427 SCI comparison without imposing the FCI spin criterion."""

import re
from pathlib import Path

import numpy as np
from client import local_spin

from domains import analyze, coefficients, write_csv

if __name__ == "__main__":
    log = Path("embedding.out").read_text()
    if not all(
        token in log
        for token in (
            "SCF run converged in",
            "rs-DFT embedding run converged in",
            "PROGRAM ENDED AT",
        )
    ):
        raise ValueError("Calculation did not finish")
    total = float(re.findall(r"Total rs-DFT energy:\s+(\S+)", log)[-1])
    with np.load("state.npz") as f:
        d, g = f["rdm1"], f["rdm2"]
        a, b = f["rdm1s"]
        s2 = float(f["spin_square"])
        if not (
            abs(s2) < 0.05 and f["projected_residual"] <= 1e-6 and f["tau"] == 5e-5
        ):
            raise ValueError("Check SCI spin or residual")
        np.testing.assert_allclose(
            np.sum(f["h1"] * d) + 0.5 * np.sum(f["eri"] * g) + f["inactive"],
            total,
            rtol=0,
            atol=1e-7,
        )
    labels = np.repeat(np.arange(496), [29] * 486 + [14] * 10)
    c = coefficients(Path("orbitals.dat"), labels, 14)
    (overlap,) = Path.cwd().glob("*-S_SPIN_1*.csr")
    p = local_spin.weights(c, local_spin.apply_overlap(overlap, c), labels)
    rows, arrays = analyze(10, p, d, (a, b, g, s2))
    for row in rows:
        print(row)
    np.savez_compressed("domains.npz", **arrays)
    write_csv(Path("domains.csv"), rows)
