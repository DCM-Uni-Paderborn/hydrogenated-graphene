"""Geometry and reference spin polarization from the two CP2K relaxations."""

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CELL = 38.366307 * np.array([[1.0, 0.0, 0.0], [0.5, np.sqrt(0.75), 0.0]])
SHIFTS = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ CELL
CENTERS = "spin_analysis_H_C_3C"


def coords(n):
    xyz = np.loadtxt(
        HERE.parent / "geometries" / f"{n}H.xyz", skiprows=2, usecols=(1, 2, 3)
    )
    xyz[:, :2] = (xyz[:, :2] @ np.linalg.inv(CELL[:, :2]) % 1) @ CELL[:, :2]
    return xyz


def table(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def save_input(source, target):
    def normalized(path):
        return (
            "\n".join(line.rstrip() for line in path.read_text().splitlines()).rstrip()
            + "\n"
        )

    text = normalized(source)
    if target.exists():
        assert normalized(target) == text
    target.write_text(text)


def relaxations(root, inputs, files):
    """Match the embedded coordinates against the last stored UKS geometry."""
    moments = []
    for n, run in [
        (4, "c_40/ls"),
        (10, "gamma@exp"),
    ]:
        path = root / "pbe" / f"{n}H" / "opt_uks" / "tzp" / run
        inp = path / "graphene.inp"
        xyz = path / re.search(r"coord_file_name\s+(\S+)", inp.read_text()).group(1)
        save_input(inp, inputs / f"{n}H_relax.inp")
        save_input(xyz, inputs / xyz.name)
        out = (path / "graphene.out").read_text()
        assert "GEOMETRY OPTIMIZATION COMPLETED" in out
        last = (path / "graphene-pos-1.xyz").read_text().splitlines()[-(486 + n) :]
        final = np.loadtxt(last, usecols=(1, 2, 3))
        target = np.loadtxt(
            HERE.parent / "geometries" / f"{n}H.xyz", skiprows=2, usecols=(1, 2, 3)
        )
        np.testing.assert_allclose(final, target, atol=6.0e-6, rtol=0)
        block = out.rsplit("Mulliken Population Analysis", 1)[1]
        rows = block.splitlines()[3 : n + 489]
        assert [int(r.split()[0]) for r in rows] == list(range(1, 487 + n))
        spins = [float(r.split()[-1]) for r in rows]
        assert abs(sum(spins)) < 1e-4
        moments.extend(
            {"nH": n, "atom": i + 1, "moment": v} for i, v in enumerate(spins)
        )
        for source in (inp, xyz, path / "graphene.out", path / "graphene-pos-1.xyz"):
            with source.open("rb") as stream:
                files[str(source.relative_to(root))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    table("pbe.csv", moments)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Directory containing pbe/")
    args = cli.parse_args()
    files = {}
    relaxations(args.root, HERE / "inputs", files)
    recorded = set((HERE / "archive.sha256").read_text().splitlines())
    if not all(f"{digest}  {path}" in recorded for path, digest in files.items()):
        raise ValueError("Check geometry provenance")
