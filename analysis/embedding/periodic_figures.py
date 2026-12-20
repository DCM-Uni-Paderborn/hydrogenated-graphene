"""Build the periodic reference tables and plots from matched, validated FCI runs."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from analyze import HERE, check_model, figures, geometry, transfer_metrics
from analyze import rows as read_rows
from domain_checks import compare as compare_model
from domain_checks import model
from domains import write_csv
from pair_tests import compare
from spatial_contrast import contrast
from verify_state import verify


def check_inputs(src, n):
    hashes = {
        file: digest
        for digest, file in (
            row.split() for row in (src / "source.sha256").read_text().splitlines()
        )
    }
    for key, path in (
        ("embedding.inp", HERE / "inputs" / f"{n}H_restart.inp"),
        (f"{n}H.xyz", HERE.parent / "geometries" / f"{n}H.xyz"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(f"{n}H reference input mismatch for {key}")
    if not (src / "periodic.txt").is_file() or not (src / "roots.npz").is_file():
        raise ValueError(f"Missing periodic record or independent roots for {n}H")


def core_terms(dest, left):
    """Reduce the three original 4H partitions evaluated on the same FCI state."""
    with (dest / "replay.csv").open() as stream:
        terms = list(csv.DictReader(stream))
    summary = []
    for key in dict.fromkeys(t["partition"] for t in terms):
        diag, opp = [], []
        for t in terms:
            if t["partition"] != key:
                continue
            i, j = int(t["i"]) - 1, int(t["j"]) - 1
            if i == j:
                diag.append(float(t["L"]))
            elif left[i] != left[j]:
                opp.append(float(t["L"]))
        if len(diag) != 4 or len(opp) != 4:
            raise ValueError(f"Incomplete 4H spin terms for {key}")
        summary.append(
            {"region": key, "diagonal": np.mean(diag), "opposite": np.mean(opp)}
        )
    write_csv(dest / "core_terms.csv", summary)


def cell(src, n, dest):
    check_inputs(src, n)
    verify(src, dest, "state.npz")
    m = n + 4
    idx, energy, thermal = np.loadtxt(
        src / "orbitals.csv", delimiter=",", skiprows=1, unpack=True
    )
    np.testing.assert_array_equal(idx, np.arange(971, 971 + m))
    if not np.all((0 <= thermal) & (thermal <= 2)) or not np.all(np.diff(energy) >= 0):
        raise ValueError("Check orbital order and occupations")
    with np.load(src / "state.npz") as state:
        if "tau" in state or state["rdm1"].shape != (m, m):
            raise ValueError("Expected the reference FCI state")
    with np.load(src / "domains.npz") as data:
        p, d, mask = data["P"], data["D"], data["nearest_mask"]
        sites, rows, _ = compare(n, data, ["nearest"], thermal)
        if n == 10:
            split, errors = contrast(data)
            write_csv(dest / "spatial_sites.csv", split)
            write_csv(dest / "spatial_errors.csv", errors)
    xyz, hosts, left, nn, radius, _ = geometry(n)
    if n == 4:
        core_terms(dest, left)
    shell = nn.any(axis=0)
    np.testing.assert_array_equal(mask[:-1].any(axis=0).sum(), {4: 20, 10: 48}[n])
    np.testing.assert_array_equal(mask[:-1, :486] & shell, nn)
    np.testing.assert_array_equal(mask[:-1, hosts], np.eye(n, dtype=bool))
    np.testing.assert_array_equal(mask[:-1, 486:], np.eye(n, dtype=bool))
    w = 2 * d - d @ d
    z = np.einsum("aij,ji->a", p, w)
    check_model(n, hosts, left, nn, z)
    for s, neighbors in zip(sites, nn, strict=True):
        s["per_neighbor"] = z[:486][neighbors].mean()
    write_csv(dest / "first_shell.csv", sites)
    moments = np.array(
        [float(r["moment"]) for r in read_rows("pbe.csv") if int(r["nH"]) == n]
    )
    keep = np.setdiff1d(np.arange(486), hosts)
    zt = np.einsum("aii,i->a", p, thermal * (2 - thermal))
    q = np.array([s["q"] for s in sites])
    np.testing.assert_allclose(mask[:-1] @ z, q, rtol=0, atol=1e-9)
    pairs = [
        {
            "nH": n,
            "i": r["i"],
            "j": r["j"],
            "same": r["same"],
            "distance": r["distance"],
            "spin": r["Lij"],
            "qi": q[r["i"] - 1],
            "qj": q[r["j"] - 1],
        }
        for r in rows
    ]
    total = w.trace()
    h, host, first, rest = (
        z[486:].sum(),
        z[hosts].sum(),
        z[:486][shell].sum(),
        z[mask[-1]].sum(),
    )
    np.testing.assert_allclose(
        [h + host + first, z.sum()], [q.sum(), total], rtol=0, atol=2e-6
    )
    cumul = np.cumsum(z[np.argsort(radius, kind="stable")]) / z.sum()
    no = np.linalg.eigvalsh(d)[::-1]
    k = m // 2
    z2 = np.einsum("aij,ji->a", p, w @ w)
    with np.load(src / "roots.npz") as roots:
        c = roots["frontier_weights"]
        largest = float(roots["largest_weight"])
        if not (np.all(c >= 0) and c.max() <= largest <= 1 and c.sum() <= 1 + 1e-9):
            raise ValueError("Check configuration weights")
    summary = {
        "nH": n,
        "total": total,
        "H": h,
        "host": host,
        "shell": first,
        "remaining": rest,
        "coverage": q.sum() / total,
        "coverage_thermal": zt[~mask[-1]].sum() / zt.sum(),
        "pbe_nonhost_r": np.corrcoef(abs(moments[keep]), z[keep])[0, 1],
        "total_squared": np.trace(w @ w),
        "coverage_squared": z2[~mask[-1]].sum() / z2.sum(),
        "atoms_6A": (radius <= 6).sum(),
        "fraction_6A": z[radius <= 6].sum() / z.sum(),
        "fraction_half": cumul[len(z) // 2 - 1],
        "atoms_90": (cumul >= 0.9).argmax() + 1,
        "gap_ha": energy[k] - energy[k - 1],
        "occ1": thermal[k - 1],
        "occ2": thermal[k],
        "natural1": no[k - 1],
        "natural2": no[k],
        "closed": c[0, 0],
        "double": c[1, 1],
        "singles": c[0, 1] + c[1, 0],
        "largest": largest,
    }
    return (xyz, hosts, left, radius, z), pairs, (thermal, no), summary


def build(ref, out, systems):
    if out.exists():
        raise FileExistsError(
            "Use a new directory separate from the archive and manuscript"
        )
    for n in systems:
        check_inputs(ref / f"{n}H", n)
    primary, spectra, pairs, summaries = {}, {}, [], []
    for n in systems:
        primary[n], rows, spectra[n], summary = cell(ref / f"{n}H", n, out / f"{n}H")
        pairs.extend(rows)
        summaries.append(summary)
    write_csv(out / "populations.csv", summaries)
    if len(systems) == 2:
        for p in pairs:
            if p["nH"] == 10 and (
                abs(p["spin"]) >= 0.032
                or p["qi"] * p["qj"] >= 0.037
                or p["distance"] >= 23
            ):
                raise ValueError("Expand pair plot axes to include the new data")
        write_csv(out / "transfer.csv", transfer_metrics(pairs))
        for same in (1, 0):
            subset = [
                p
                for p in pairs
                if p["nH"] == 10
                and p["same"] == same
                and {5, 9}.isdisjoint((p["i"], p["j"]))
            ]
            print(
                "Equal-size first shells, same, pairs, r",
                same,
                len(subset),
                np.corrcoef(
                    [p["qi"] * p["qj"] for p in subset],
                    [abs(p["spin"]) for p in subset],
                )[0, 1],
            )
        _, model_data = model(10)
        with np.load(ref / "10H" / "domains.npz") as periodic:
            compare_model(model_data, periodic, out / "domain_pairs.csv", out)
        figures(out, primary, pairs, spectra)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--reference", type=Path, default=HERE / "reference")
    cli.add_argument("--cell", type=int, choices=[4, 10], help="One cell, tables only")
    args = cli.parse_args()
    build(args.reference, args.output, [args.cell] if args.cell else [4, 10])
