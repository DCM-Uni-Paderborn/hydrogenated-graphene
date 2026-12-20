"""Compare two self-consistent 10H windows with fixed-potential SCI controls."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from collective import orbital_terms
from scipy.constants import physical_constants
from domains import HERE, analyze, regions, write_csv
from notebook_check import notebook
from verify_state import close, verify


def check_window(src):
    hashes = dict(
        line.split()[::-1] for line in (src / "source.sha256").read_text().splitlines()
    )
    for name, path in (
        ("10H.xyz", HERE.parent / "geometries/10H.xyz"),
        ("embedding.inp", HERE / "inputs/10H_20_20.inp"),
        ("fixed_5e-06.npz", src / "fixed_5e-06.npz"),
        ("selected_roots.csv", src / "selected_roots.csv"),
    ):
        if sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Check 10H window record: {name}")
    levels = np.loadtxt(src / "orbitals.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(levels[:, 0], np.arange(968, 988))
    with np.load(src / "domains.npz") as data:
        p = data["P"][~data["nearest_mask"][-1]].sum(0)
    print(
        "Gaps (eV)",
        np.diff(levels[:, 1])[[2, 16]] * physical_constants["Hartree energy in eV"][0],
    )
    for part in (slice(3), slice(3, 17), slice(17, 20)):
        a = p[part, part]
        print(
            "Shell weight: mean and maximum",
            np.trace(a) / len(a),
            np.linalg.eigvalsh((a + a.T) / 2)[-1],
        )
    with np.load(src / "state.npz") as f:
        close(f["tau"], 5e-5, 0)
        roots = np.loadtxt(src / "selected_roots.csv", delimiter=",", skiprows=1)
        if (
            roots.shape != (2, 3)
            or not np.isfinite(roots).all()
            or roots[1, 0] <= roots[0, 0]
            or np.any(roots[:, 2] < 0)
            or np.max(roots[:, 2]) >= 1e-6
        ):
            raise ValueError("Check the two projected roots")
        close(roots[0, 0], f["energy"], 1e-9)
        close(roots[0, 1], f["spin_square"], 1e-6)
        print(
            "Two-root separation (mHa), spin squares",
            1000 * (roots[1, 0] - roots[0, 0]),
            roots[:, 1],
        )
        with np.load(src / "fixed_5e-06.npz") as tight:
            close(tight["tau"], 5e-6, 0)
            strings = tight["strings"]
            if (
                not np.isin(f["strings"], strings).all()
                or tight["energy"] > f["energy"]
            ):
                raise ValueError("Check nesting and variational ordering")
            print(
                "Tight minus reference at fixed (20,20) potential (mHa)",
                1000 * (tight["energy"] - f["energy"]),
            )
        if (
            f["rdm1"].shape != (20, 20)
            or len(strings) != len(np.unique(strings))
            or any(int(s).bit_count() != 10 or not 0 <= s < 2**20 for s in strings)
        ):
            raise ValueError("Unexpected 10H SCI sector")


def check_projection(source, arrays, terms):
    """Replay the 45 off-diagonal frontier terms with the spin-block formulas."""
    # Use the independent FCI eigenvector and the original selected SCI state.
    with np.load(source) as state:
        ds, gs = state["rdm1s"], state["rdm2s"]
    close(ds[0], ds[1], 1e-10)
    m = len(ds[0])
    _, u = np.linalg.eigh(sum(ds))
    v = u[:, m // 2 - 1 : m // 2 + 1]
    f = v @ v.T
    shells = np.einsum("xa,aij->xij", arrays["nearest_mask"][:-1], arrays["P"])
    front = f @ shells @ f
    # Complete the partition so the one-sided Mulliken representation sums to I.
    blocks = np.concatenate([front, [np.eye(m) - front.sum(0)]])
    projected = notebook(blocks, ds, gs)
    diff = [abs(t["Kff"] - projected[t["i"] - 1, t["j"] - 1]) for t in terms]
    assert len(diff) == 45
    close(diff, 0, 1e-10)
    print("Maximum frontier spin-block discrepancy", max(diff))


def compare(dest):
    ref = HERE / "reference/10H"
    wide = HERE / "reference/10H_20_20"
    check_window(wide)
    cases = (
        ("FCI14", ref, "state.npz"),
        ("fixed14_5e-5", ref, "fixed_5e-05.npz"),
        ("fixed14_5e-6", ref, "fixed_5e-06.npz"),
        ("SCI20", wide, "state.npz"),
        ("fixed20_5e-6", wide, "fixed_5e-06.npz"),
    )
    dest.mkdir(parents=True)
    states, pairs = [], []
    ij = np.triu_indices(10, 1)
    for label, src, filename in cases:
        verify(src, dest / label, filename)
        with np.load(src / filename) as f, np.load(src / "domains.npz") as data:
            d, g, ds = f["rdm1"], f["rdm2"], f["rdm1s"]
            _, a = analyze(10, data["P"], d, (*ds, g, float(f["spin_square"])))
            energy = float(f["inactive"] + f["energy"])
            if label == "FCI14":
                base, e0 = a, energy
            occ = np.linalg.eigvalsh(d)[::-1]
            k = len(d) // 2
            sites, terms, _ = orbital_terms(label, a, g, ds)
            if filename == "state.npz" or len(d) == 20:
                check_projection(
                    src / ("roots.npz" if label == "FCI14" else filename), a, terms
                )
            if label == "SCI20":
                reference_pairs = a["nearest_L"][ij]
            if label == "fixed20_5e-6":
                delta = abs(a["nearest_L"][ij] - reference_pairs)
                print(
                    "Absolute changes over 45 first-shell pairs, mean and maximum",
                    delta.mean(),
                    delta.max(),
                )
            shares = {(r["i"], r["j"]): r["Kff"] / r["K"] for r in terms}
            q5, q9 = (sites[i]["per_C"] for i in (4, 8))
            f5, f9 = (sites[i]["central_per_C"] for i in (4, 8))
            states.append(
                {
                    "case": label,
                    "energy_ha": f"{energy:.12f}",
                    "delta_mHa": 1000 * (energy - e0),
                    "determinants": int(f["determinants"]),
                    "S2": float(f["spin_square"]),
                    "residual_ha": float(f["projected_residual"]),
                    "Neff": occ @ (2 - occ),
                    "n_plus": occ[k - 1],
                    "n_minus": occ[k],
                    "q5_per_C": q5,
                    "q9_per_C": q9,
                    "contrast": q9 - q5,
                    "frontier_share": (f9 - f5) / (q9 - q5),
                    "K59_share": shares[5, 9],
                    "K27_share": shares[2, 7],
                    "K_median": np.median(list(shares.values())),
                }
            )
            for region in regions(10)[1]:
                mask = a[region + "_mask"]
                np.testing.assert_array_equal(mask, base[region + "_mask"])
                local, other = a[region + "_L"], base[region + "_L"]
                if len(d) == 20:
                    # Replay the original spin-block contraction, including the rest of the sheet.
                    blocks = np.einsum("xa,aij->xij", mask, a["P"])
                    close(notebook(blocks, ds, f["rdm2s"]), local, 1e-8)
                pairs.append(
                    {
                        "case": label,
                        "region": region,
                        "L59": local[4, 8],
                        "L27": local[1, 6],
                        "ratio": abs(local[1, 6] / local[4, 8]),
                        "flips": np.count_nonzero(
                            np.sign(local[ij]) != np.sign(other[ij])
                        ),
                        "max_delta": np.max(np.abs(local[ij] - other[ij])),
                    }
                )
    write_csv(dest / "window_states.csv", states)
    write_csv(dest / "window_pairs.csv", pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    compare(cli.parse_args().output)
