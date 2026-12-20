"""Remove each site from the 10H pair table before repeating both prediction tests."""

import argparse
from pathlib import Path

import numpy as np

from domains import regions, write_csv
from pair_tests import compare
from spatial_contrast import contrast


def error(i, j, y, x, both):
    # With unequal class sizes, average the one-site error over sites, not pairs.
    endpoints = np.unique(np.r_[i, j])
    fits = zip(i, j, strict=True) if both else ((site,) for site in endpoints)
    scores = []
    for excluded in fits:
        touches_i = np.isin(i, excluded)
        touches_j = np.isin(j, excluded)
        train = ~(touches_i | touches_j)
        test = touches_i & touches_j if both else ~train
        if not test.any() or (both and test.sum() != 1):
            raise ValueError("Invalid prediction fold")
        dx = x - x[train].mean(axis=0)
        dy = y - y[train].mean()
        ss = np.sum(dx[train] ** 2, axis=0)
        if np.any(ss < 1e-20):
            raise ValueError("Constant training descriptor")
        slope = (dy[train] @ dx[train]) / ss
        scores.append(abs(dy[test, None] - dx[test] * slope).mean(axis=0))
    return np.mean(scores, axis=0)


def sensitivity(arrays):
    sites, _ = contrast(arrays)
    diff = np.array([r["contrast"] for r in sites])
    masks = regions(10)[1]
    _, pairs, _ = compare(10, arrays, masks)
    results = []
    for name in masks:
        for same in (1, 0):
            group = [p for p in pairs if p["region"] == name and p["same"] == same]
            i, j = np.array([[p["i"], p["j"]] for p in group]).T
            spin = abs(np.array([p["Lij"] for p in group]))
            columns = {
                k: np.array([p[k] for p in group])
                for k in ("qiqj", "abs_mimj", "distance")
            }
            if name == "spatial":
                columns["contrast"] = abs(diff[i - 1] * diff[j - 1])
            x = np.column_stack(list(columns.values()))
            for drop in range(1, 11):
                keep = (i != drop) & (j != drop)
                if keep.sum() != (16 if same else 20):
                    raise ValueError("Expected 36 pairs among nine remaining sites")
                for both in (False, True):
                    mae = error(i[keep], j[keep], spin[keep], x[keep], both)
                    results.append(
                        {
                            "region": name,
                            "same": same,
                            "removed": drop,
                            "held_out": 2 if both else 1,
                            "contrast": "",
                            **dict(zip(columns, mae, strict=True)),
                        }
                    )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source", type=Path, help="Directory of a verified periodic 10H FCI record"
    )
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    with (
        np.load(opt.source / "domains.npz") as a,
        np.load(opt.source / "state.npz") as state,
    ):
        if state["rdm1"].shape != (14, 14) or "tau" in state:
            raise ValueError("Expected 10H FCI")
        np.testing.assert_allclose(a["D"], state["rdm1"], atol=1e-10, rtol=0)
        table = sensitivity(a)
    for row in table:
        trial = row["contrast"] if row["region"] == "spatial" else row["qiqj"]
        if trial >= min(
            row["qiqj"] if row["region"] == "spatial" else np.inf,
            row["abs_mimj"],
            row["distance"],
        ):
            print("Exception to lower prediction error", row)
    print("Comparisons", len(table))
    write_csv(opt.output, table)
