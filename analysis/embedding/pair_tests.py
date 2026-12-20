"""Evaluate the same 10H defect-held-out test at every spin-domain boundary."""

from pathlib import Path

import numpy as np

from analyze import check_centers, geometry, rows
from domains import regions, write_csv
from double_holdout import equal_shell, evaluate


def score(n, i, j, y, x):
    """Fit on pairs avoiding a site and predict all pairs containing it."""
    design = (
        np.ones((len(i), 1)) if x is None else np.column_stack((np.ones(len(i)), x))
    )
    folds = []
    for site in range(n):
        test = (i == site) | (j == site)
        fit = np.linalg.lstsq(design[~test], y[~test], rcond=None)[0]
        folds.append(abs(design[test] @ fit - y[test]).mean())
    return folds


def compare(n, arrays, keys, thermal=None):
    _, hosts, left, nn, _, distance = geometry(n)
    check_centers(n, hosts, nn)
    if n == 10:
        np.testing.assert_array_equal(hosts[[4, 8]] + 1, [175, 256])
    color, masks = regions(n)
    np.testing.assert_array_equal(color == color[0], left)
    i, j = np.triu_indices(n, 1)
    same = left[i] == left[j]
    assert (len(i), same.sum()) == {10: (45, 20), 4: (6, 2)}[n]
    pbe = [row for row in rows("pbe.csv") if int(row["nH"]) == n]
    np.testing.assert_array_equal(
        [int(row["atom"]) for row in pbe], np.arange(1, 487 + n)
    )
    moment = np.array([float(row["moment"]) for row in pbe])
    p, d = arrays["P"], arrays["D"]
    w = 2 * d - d @ d
    operators = {"plain": np.eye(len(d)), "u4": w @ w, "u": w}
    if thermal is not None:
        operators["thermal"] = np.diag(thermal * (2 - thermal))
    weights = {name: np.einsum("aij,ji->a", p, op) for name, op in operators.items()}
    pairs, results, sites = [], [], []
    for key in keys:
        mask = masks[key]
        np.testing.assert_array_equal(mask, arrays[key + "_mask"])
        spin = arrays[key + "_L"][:n, :n]
        np.testing.assert_allclose(spin, spin.T, atol=2e-8, rtol=0)
        q = {name: (mask @ v)[:n] for name, v in weights.items()}
        np.testing.assert_allclose(q["u"], arrays[key + "_q"][:n], atol=1.0e-10, rtol=0)
        q["count"] = mask[:n].sum(1)
        pbe_sum = mask[:n] @ moment
        q["pbe"] = abs(pbe_sum)
        for k in range(n):
            sites.append(
                {
                    "region": key,
                    "site": k + 1,
                    "host": hosts[k] + 1,
                    "atoms": q["count"][k],
                    "q": q["u"][k],
                    "m": pbe_sum[k],
                    "Lii": spin[k, k],
                }
            )
        for a, b, eq in zip(i, j, same, strict=True):
            pairs.append(
                {
                    "region": key,
                    "i": a + 1,
                    "j": b + 1,
                    "same": int(eq),
                    "distance": distance[a, b],
                    "Lij": spin[a, b],
                    "Lii": spin[a, a],
                    "Ljj": spin[b, b],
                    "qiqj": q["u"][a] * q["u"][b],
                    "abs_mimj": q["pbe"][a] * q["pbe"][b],
                }
            )
        if n != 10:
            continue
        for group in [1, 0]:
            a, b = i[same == group], j[same == group]
            y = abs(spin[a, b])
            x = {
                "mean": None,
                "distance": distance[a, b],
                **{k: v[a] * v[b] for k, v in q.items()},
            }
            for name, v in x.items():
                folds = score(n, a, b, y, v)
                r = None
                if v is not None and np.ptp(v) > 1e-14 and np.ptp(y) > 1e-14:
                    r = np.corrcoef(v, y)[0, 1]
                results.append(
                    {
                        "region": key,
                        "same": group,
                        "count": len(y),
                        "descriptor": name,
                        "r": r,
                        "mae": np.mean(folds),
                        "positive": np.sum(spin[a, b] > 0),
                        "negative": np.sum(spin[a, b] < 0),
                        **{f"omit_{k + 1}": val for k, val in enumerate(folds)},
                    }
                )
    return sites, pairs, results


def report(n, arrays, dest, thermal=None):
    tables = compare(n, arrays, regions(n)[1], thermal)
    for name, table in zip(("sites", "pairs", "metrics"), tables, strict=True):
        if table:
            write_csv(Path(dest) / (name + ".csv"), table)
    if n == 10:
        held = []
        for key in regions(n)[1]:
            subset = [r for r in tables[1] if r["region"] == key]
            columns = ("i", "j", "same", "Lij", "distance", "qiqj", "abs_mimj")
            args = tuple(np.array([r[k] for r in subset]) for k in columns)
            fits = evaluate(*args)
            if key == "nearest":
                counts = arrays["nearest_mask"][:n].sum(1)
                write_csv(Path(dest) / "equal_shell.csv", equal_shell(*args, counts))
            held.extend(
                {
                    "region": key,
                    "same": row["same"],
                    "descriptor": row["descriptor"],
                    "mae": row["mae"],
                }
                for row in fits
            )
            l = arrays[key + "_L"]
            print(
                key,
                "L59/L27",
                l[4, 8],
                l[1, 6],
                "MAE(q) same/opp",
                *[
                    r["mae"]
                    for r in tables[2]
                    if r["region"] == key and r["descriptor"] == "u"
                ],
            )
        write_csv(Path(dest) / "double_holdout.csv", held)
