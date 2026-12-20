"""Paired sensitivity to fixed-H SCI selection or the 10H interaction range.

Differences are alternative minus reference. Compare the same physical
regions in both states. Never fit a model to pooled pairs from two runs.
"""

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
from scipy.constants import physical_constants

from domains import regions, write_csv
from extract import HERE
from periodic_figures import check_inputs
from verify_state import verify


def check_cutoff(src, other):
    """Check that the 12 A run is a controlled comparison with the 10 A run."""
    text = (HERE / "inputs/10H_restart.inp").read_bytes()
    if text.count(b"@set hfcut 10.0\n") != 1 or text.count(b"${hfcut}") != 2:
        raise ValueError("Check both long-range kernels")
    target = text.replace(b"@set hfcut 10.0\n", b"@set hfcut 12.0\n")
    if (HERE / "inputs/10H_12A.inp").read_bytes() != target:
        raise ValueError("Check the archived 12 A input")

    def digests(folder):
        return dict(
            line.split()[::-1]
            for line in (folder / "source.sha256").read_text().splitlines()
        )

    old, new = digests(src), digests(other)
    if new["embedding.inp"] != hashlib.sha256(target).hexdigest():
        raise ValueError("Additional changes in 12 A input")
    for key in ("10H.xyz", "stefano.wfn"):
        if old[key] != new[key]:
            raise ValueError(f"{key} differs between runs")
    bohr = physical_constants["Bohr radius"][0] * 1e10
    scf = []
    for folder, radius in ((src, 10), (other, 12)):
        log = (folder / "periodic.txt").read_text()
        if "Longrange truncated Coulomb" not in log or "TRUNCATED MIX_CL" not in log:
            raise ValueError("Missing range-truncated interaction")
        (eri,) = re.findall(r"ERI operator cutoff radius \(au\)\s+(\S+)", log)
        short, mixed = re.findall(r"Cutoff Radius \[angstrom\]:\s+(\S+)", log)
        (energy,) = re.findall(r"Total energy:\s+(\S+)", log)
        np.testing.assert_allclose(float(eri), radius / bohr, rtol=0, atol=0.00051)
        np.testing.assert_allclose(float(mixed), radius, rtol=0, atol=1e-8)
        scf.append((float(energy), float(short)))
    np.testing.assert_allclose(scf[0], scf[1], rtol=0, atol=1e-8)
    with np.load(src / "domains.npz") as a, np.load(other / "domains.npz") as b:
        np.testing.assert_allclose(a["P"], b["P"], rtol=0, atol=1e-8)
    with np.load(src / "state.npz") as s, np.load(other / "state.npz") as t:
        if "tau" in t or np.allclose(t["eri"], s["eri"], rtol=0, atol=1e-10):
            raise ValueError(
                "Expected a second FCI run with different two-electron integrals"
            )


def summary(path, label, reference):
    with np.load(path) as s:
        e = np.linalg.eigvalsh(s["rdm1"])[::-1]
        k = len(e) // 2
        if label.startswith("SCI"):
            np.testing.assert_equal(float(s["tau"]), float(label[4:]))
        # Subtract the large inactive offsets separately before adding.
        delta = float(s["energy"] - reference["energy"]) + float(
            s["inactive"] - reference["inactive"]
        )
        return {
            "run": label,
            "determinants": int(s["determinants"]),
            "energy_ha": f"{float(s['energy'] + s['inactive']):.12f}",
            "delta_E_ha": delta,
            "fraction": int(s["determinants"]) / int(reference["determinants"]),
            "residual_ha": float(s["projected_residual"]),
            "S2": float(s["spin_square"]),
            "n_lower": e[k - 1],
            "n_upper": e[k],
            "Neff": e @ (2 - e),
        }


def table(path, keys):
    with path.open(newline="") as stream:
        r = list(csv.DictReader(stream))
    data = {tuple(x[k] for k in keys): x for x in r}
    if not data or len(data) != len(r):
        raise ValueError(f"Missing or duplicated rows in {path}")
    return data


def comparison(n, base, trial, label):
    keys = ("region", "i", "j")
    a, b = (table(x / "pairs.csv", keys) for x in (base, trial))
    i, j = np.triu_indices(n, 1)
    color, masks = regions(n)
    expected = {
        (name, str(k + 1), str(l + 1))
        for name in masks
        for k, l in zip(i, j, strict=True)
    }
    if a.keys() != expected or b.keys() != expected:
        raise ValueError("Expected every distinct pair for every region")
    pairs = []
    for key, p in a.items():
        t = b[key]
        region, u, v = key
        if (
            p["distance"] != t["distance"]
            or p["same"] != t["same"]
            or int(p["same"]) != (color[int(u) - 1] == color[int(v) - 1])
        ):
            raise ValueError("Inconsistent pair geometry")
        x, y = float(p["Lij"]), float(t["Lij"])
        pairs.append(
            {
                "run": label,
                "region": region,
                "i": int(u),
                "j": int(v),
                "same": int(p["same"]),
                "L_ref": x,
                "L_trial": y,
                "delta_L": y - x,
                "sign_change": int(x * y < 0),
                "delta_magnitude": abs(y) - abs(x),
                "delta_qiqj": float(t["qiqj"]) - float(p["qiqj"]),
                "delta_Lii": float(t["Lii"]) - float(p["Lii"]),
                "delta_Ljj": float(t["Ljj"]) - float(p["Ljj"]),
            }
        )
    errors = []
    for name in masks:
        for group in (1, 0):
            rows = [p for p in pairs if p["region"] == name and p["same"] == group]
            worst = max(rows, key=lambda r: abs(r["delta_L"]))
            errors.append(
                {
                    "run": label,
                    "region": name,
                    "same": group,
                    "count": len(rows),
                    "mae": np.mean([abs(r["delta_L"]) for r in rows]),
                    "max_abs": abs(worst["delta_L"]),
                    "i_max": worst["i"],
                    "j_max": worst["j"],
                    "sign_changes": sum(r["sign_change"] for r in rows),
                }
            )
    tests = []
    if n == 10:
        for filename, method in [
            ("metrics.csv", "one"),
            ("double_holdout.csv", "both"),
        ]:
            p, t = (
                table(x / filename, ("region", "same", "descriptor"))
                for x in (base, trial)
            )
            for name in masks:
                for group in ("1", "0"):
                    for descriptor in ("u", "pbe", "distance"):
                        key = (name, group, descriptor)
                        start, end = float(p[key]["mae"]), float(t[key]["mae"])
                        tests.append(
                            {
                                "run": label,
                                "region": name,
                                "same": int(group),
                                "omit": method,
                                "descriptor": descriptor,
                                "mae_ref": start,
                                "mae_trial": end,
                                "delta_mae": end - start,
                            }
                        )
    return pairs, errors, tests


def run(src, out, cutoff=None):
    if out.exists():
        raise FileExistsError(out)
    with np.load(src / "state.npz") as f:
        n = len(f["rdm1"]) - 4
        reference = {key: f[key] for key in ("energy", "inactive", "determinants")}
        if n not in (4, 10) or "tau" in f:
            raise ValueError("Expected 4H or 10H FCI")
    check_inputs(src, n)
    cases = [(f"SCI_{tau}", src, f"fixed_{tau}.npz") for tau in ("5e-05", "5e-06")]
    if cutoff is not None:
        if n != 10:
            raise ValueError("Only 10H has a range control")
        check_cutoff(src, cutoff)
        cases.append(("FCI_12A", cutoff, "state.npz"))
    verify(src, out / "FCI", "state.npz")
    results = [summary(src / "state.npz", "FCI", reference)]
    all_pairs, errors, metrics = [], [], []
    for label, folder, file in cases:
        verify(folder, out / label, file)
        r = summary(folder / file, label, reference)
        if label.startswith("SCI") and r["delta_E_ha"] < -1e-8:
            raise ValueError("Fixed-H SCI energy below FCI")
        results.append(r)
        pairs, delta, tests = comparison(n, out / "FCI", out / label, label)
        all_pairs.extend(pairs)
        errors.extend(delta)
        metrics.extend(tests)
    write_csv(out / "states.csv", results)
    write_csv(out / "pair_changes.csv", all_pairs)
    write_csv(out / "pair_errors.csv", errors)
    if metrics:
        write_csv(out / "test_changes.csv", metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cutoff", type=Path, help="Complete 12 A record")
    args = cli.parse_args()
    run(args.reference, args.output, args.cutoff)
