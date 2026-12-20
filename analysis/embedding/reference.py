"""Collect the numerical CP2K record for one completed restart calculation."""

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np


def levels(path, m, *, first_mo=971):
    """Use the last table, as for the spherical MO coefficients in domains.py."""
    text = path.read_text().rsplit("SPHERICAL EIGENVECTORS", 1)[1]
    lines = text.splitlines()
    data = []
    for k, line in enumerate(lines):
        tags = line.split()
        if len(tags) < 2 or tags[0] != "MO|" or not all(t.isdigit() for t in tags[1:]):
            continue
        idx = list(map(int, tags[1:]))
        e, f = (list(map(float, lines[k + j].split()[1:])) for j in (1, 3))
        data.extend(zip(idx, e, f, strict=True))
    a = np.array(data)
    np.testing.assert_array_equal(a[:, 0], np.arange(first_mo, first_mo + m))
    if not np.all(np.isfinite(a)) or np.any((a[:, 2] < 0) | (a[:, 2] > 2)):
        raise ValueError("Check orbital energies and occupations")
    return a


def excerpt(text):
    """Keep the original numbers and terminal flags, without identifying metadata."""
    keep = []
    block = False
    for line in text.splitlines():
        if line.strip() in {
            "Active Orbital Indices for spin  1",
            "Active space density matrix for spin  1",
            "Natural orbitals occupation numbers for spin  1",
        }:
            block = True
        if block or re.search(
            r"^\s*\d+\s+(NoMix/Diag\.|Broy\./Diag\.|P_Mix)\s+|SCF run converged in|"
            r"rs-DFT embedding run converged in|PROGRAM ENDED AT|"
            r"^\s*HFX_INFO\| (Interaction Potential:|Cutoff Radius)|"
            r"^\s*(ERI operator |Total energy:)|"
            r"^\s*(Active|Inactive|Total rs-DFT) energy:",
            line,
        ):
            keep.append(line.rstrip())
        if not line.strip():
            block = False
    return "\n".join(keep) + "\n"


def collect(src, dest):
    text = (src / "embedding.out").read_text()
    if (
        "PROGRAM ENDED AT" not in text
        or "rs-DFT embedding run converged in" not in text
    ):
        raise ValueError("Incomplete run")
    with np.load(src / "domains.npz") as data:
        m = data["D"].shape[0]
        p = data["P"]
        n = len(p) - 486
        if (n, m) not in ((4, 8), (10, 14), (10, 20)):
            raise ValueError("Check structure and active window")
        np.testing.assert_allclose(p.sum(0), np.eye(m), atol=2e-7, rtol=0)
    first_mo = (1944 + n - m) // 2 + 1
    mos = levels(src / "orbitals.dat", m, first_mo=first_mo)
    (overlap,) = src.glob("*-S_SPIN_1*.csr")
    paths = [
        src / f
        for f in (
            f"{n}H.xyz",
            "embedding.inp",
            "embedding.out",
            "stefano.wfn",
            "embedding-RESTART.wfn",
            "orbitals.dat",
            "state.npz",
            "active.fcidump",
            "domains.npz",
        )
    ]
    digests = []
    for path in [*paths, overlap]:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        digests.append(f"{digest}  {path.name}\n")
    dest.mkdir()
    (dest / "source.sha256").write_text("".join(digests))
    (dest / "periodic.txt").write_text(excerpt(text))
    np.savetxt(
        dest / "orbitals.csv",
        mos,
        delimiter=",",
        header="orbital,energy_ha,f",
        comments="",
        fmt=("%d", "%.14f", "%.14f"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    collect(args.source, args.dest)
