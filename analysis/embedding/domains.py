"""Enlarge periodic Mulliken domains at fixed electronic state (distances in A)."""

import argparse
import csv
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "spin_analysis").is_dir() else HERE.parents[1]
sys.path.insert(0, str(ROOT / "spin_analysis"))
from model import geometry
from spin import analyze as spin_analyze
from spin import moments


@lru_cache(maxsize=2)
def spin_blocks(n):
    """Independently contract the model in the surviving pi basis, including its core."""
    _, sites, color, keep, old, owner, radii, nearest = geometry(n)
    with np.load(ROOT / "spin_analysis" / "model_data" / f"{n}H.npz") as file:
        data = dict(file)
    ids = np.arange(n)[:, None]
    corrected = owner == ids
    labels = {"nearest": nearest, "archived": old == ids, "corrected": corrected}
    labels.update({f"radius_{r}A": corrected & (radii <= r) for r in (3, 6, 9, 12, 15)})
    result = {
        "carbon_indices": sites + 1,
        "pi_carbon_indices": keep + 1,
        "sublattice": color,
        "corrected_owner": owner + 1,
    }
    for name, group in labels.items():
        mask = np.vstack((group, ~group.any(axis=0)))
        result[name + "_mask"] = mask
        for key, block in spin_analyze(**data, groups=mask).items():
            result[name + "_" + key] = block
    return result


def regions(n):
    _, hosts, color, keep, old, owner, distances, neighbors = geometry(n)
    index = np.arange(n)
    eligible = owner == index[:, None]
    groups = {"nearest": neighbors}
    for r in (3, 6, 9, 12, 15):
        groups[f"radius_{r}A"] = eligible & (distances <= r)
    groups["corrected"] = eligible
    groups["archived"] = old == index[:, None]
    groups["spatial"] = distances.argmin(axis=0) == index[:, None]
    result = {}
    for key, group in groups.items():
        mask = np.zeros((n + 1, 486 + n), dtype=bool)
        mask[index, hosts] = True
        mask[index, 486 + index] = True
        mask[:n, keep] = group
        mask[-1] = ~mask[:n].any(axis=0)
        np.testing.assert_array_equal(mask.sum(0), 1)
        if not np.all(group[neighbors]):
            raise ValueError(f"{key} lost first-shell atoms")
        result[key] = mask
    return color, result


def analyze(n, p, d, state=None):
    """Use one consistent RDM pair for spin. Never mix printed and truncated D."""
    color, masks = regions(n)
    m = len(d)
    if p.shape != (486 + n, m, m) or d.shape != (m, m):
        raise ValueError("Inconsistent atom and active-orbital dimensions")
    np.testing.assert_allclose(p.sum(0), np.eye(m), atol=2e-7, rtol=0)
    np.testing.assert_allclose(np.trace(d), m, atol=1e-5, rtol=0)
    np.testing.assert_allclose(d, d.T, atol=1e-8, rtol=0)
    w = 2 * d - d @ d
    i, j = np.triu_indices(n, 1)
    same = color[i] == color[j]
    arrays = {"sublattice": color, "P": p, "D": d}
    rows = []
    for key, mask in masks.items():
        block = (mask @ p.reshape(486 + n, -1)).reshape(n + 1, m, m)
        q = np.einsum("aij,ji->a", block, w)
        np.testing.assert_allclose(q.sum(), np.trace(w), atol=2e-6, rtol=0)
        arrays[key + "_mask"] = mask
        arrays[key + "_q"] = q
        row = {
            "n": n,
            "region": key,
            "atoms": int(mask[:-1].sum()),
            "weight": q[:-1].sum(),
            "fraction": q[:-1].sum() / q.sum(),
        }
        if state is not None:
            da, db, gamma, s2 = state
            np.testing.assert_allclose(da + db, d, atol=1e-8, rtol=0)
            k, local = moments(da, db, gamma, block, dual=True)
            np.testing.assert_allclose(local, local.T, atol=2e-8, rtol=0)
            np.testing.assert_allclose(local.sum(), s2, atol=3e-6, rtol=0)
            if abs(s2) < 1e-10:
                np.testing.assert_allclose(local.sum(1), 0, atol=2e-6)
            arrays[key + "_K"] = k
            arrays[key + "_L"] = local
            pairs = local[i, j]
            row.update(
                diagonal=np.diag(local)[:n].mean(),
                same=pairs[same].mean(),
                opposite=pairs[~same].mean(),
                cross_sum=pairs[~same].sum(),
                s2=s2,
            )
        rows.append(row)
    return rows, arrays


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def coefficients(path, labels, m, *, first_mo=971):
    """Read the last spherical MO table, including five-digit AO indices."""
    data = np.empty((len(labels), m))
    with path.open() as stream:
        start = None
        while line := stream.readline():
            if "SPHERICAL EIGENVECTORS" in line:
                start = stream.tell()
        if start is None:
            raise ValueError("Missing MO table")
        stream.seek(start)
        stop, count = 0, 0
        for line in stream:
            if not line.startswith(" MO|"):
                continue
            row = line.partition("MO|")[2].split()
            if not row or not row[0].isdigit():
                continue
            if all(word.isdigit() for word in row):
                if stop and count != len(labels):
                    raise ValueError("Incomplete AO column")
                first, stop = stop, stop + len(row)
                if stop > m or list(map(int, row)) != list(
                    range(first_mo + first, first_mo + stop)
                ):
                    raise ValueError("Check active MO order")
                count = 0
                continue
            if (
                not stop
                or len(row) != 4 + stop - first
                or count >= len(labels)
                or int(row[0]) != count + 1
                or int(row[1]) != labels[count] + 1
                or row[2] != ("C" if labels[count] < 486 else "H")
            ):
                raise ValueError("Check AO index, element and atom order")
            data[count, first:stop] = row[4:]
            count += 1
    if stop != m or count != len(labels) or not np.isfinite(data).all():
        raise ValueError("Incomplete orbital table")
    return data


def restart(n):
    from client import local_spin

    out = Path("embedding.out").read_text()
    for flag in (
        "SCF run converged in",
        "rs-DFT embedding run converged in",
        "PROGRAM ENDED AT",
    ):
        if flag not in out:
            raise ValueError(f"Missing convergence marker: {flag}")
    total = float(re.findall(r"Total rs-DFT energy:\s+(\S+)", out)[-1])
    with np.load("state.npz") as data:
        d, gamma = data["rdm1"], data["rdm2"]
        da, db = data["rdm1s"]
        s2 = float(data["spin_square"])
        energy = np.sum(data["h1"] * d) + 0.5 * np.sum(data["eri"] * gamma)
        np.testing.assert_allclose(energy, data["energy"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(energy + data["inactive"], total, rtol=0, atol=1e-7)
        if not (abs(s2) < 1e-7 and data["projected_residual"] <= 1e-6):
            raise ValueError("Check FCI spin or residual")
    m = n + 4
    labels = np.repeat(np.arange(486 + n), [29] * 486 + [14] * n)
    c = coefficients(Path("orbitals.dat"), labels, m)
    (path,) = Path.cwd().glob("*-S_SPIN_1*.csr")
    p = local_spin.weights(c, local_spin.apply_overlap(path, c), labels)
    rows, arrays = analyze(n, p, d, (da, db, gamma, s2))
    for row in rows:
        key = row["region"]
        mask = arrays[key + "_mask"]
        _, local = local_spin.moments(d, gamma, np.einsum("xa,aij->xij", mask, p))
        np.testing.assert_allclose(local, arrays[key + "_L"], atol=1e-9, rtol=0)
        print(row)
    np.savez_compressed("domains.npz", **arrays)
    write_csv(Path("domains.csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["4H", "10H"])
    restart(int(parser.parse_args().source[:-1]))
