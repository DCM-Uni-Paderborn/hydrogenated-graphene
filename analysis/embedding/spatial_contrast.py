"""Test cancellation when the full spatial partition mixes sublattices.

For a spatial region i, retain H, host and the carbons shared with the
sublattice-restricted assignment. Subtract the weight of all other atoms
instead of adding it. The coefficient is fixed to -1, with no spin fit.
Both fits target |Lij|, not the sign of Lij or an exchange coupling.
"""

import argparse
from pathlib import Path

import numpy as np

from analyze import geometry, rows
from domains import regions, write_csv
from double_holdout import residual_map
from pair_tests import score


def contrast(a):
    n = 10
    _, hosts, left, _, _, distance = geometry(n)
    masks = regions(n)[1]
    for name in ("spatial", "corrected"):
        np.testing.assert_array_equal(a[name + "_mask"], masks[name])
        np.testing.assert_array_equal(masks[name][-1], False)
    spatial = masks["spatial"][:n]
    retained = spatial & masks["corrected"][:n]
    incoming = spatial & ~retained
    np.testing.assert_array_equal(retained[:, hosts], np.eye(n, dtype=bool))
    np.testing.assert_array_equal(retained[:, 486:], np.eye(n, dtype=bool))
    owner = masks["corrected"][:n].argmax(0)
    np.testing.assert_array_equal(incoming, spatial & (left[:, None] != left[owner]))
    p, d = a["P"], a["D"]
    atom = np.einsum("aij,ji->a", p, 2 * d - d @ d)
    r, x = retained @ atom, incoming @ atom
    q, diff = r + x, r - x
    np.testing.assert_allclose(q, a["spatial_q"][:n], rtol=0, atol=1e-10)
    pbe = [row for row in rows("pbe.csv") if int(row["nH"]) == n]
    np.testing.assert_array_equal([int(row["atom"]) for row in pbe], np.arange(1, 497))
    moment = spatial @ np.array([float(row["moment"]) for row in pbe])
    sites = [
        {
            "site": k + 1,
            "retained": retained[k].sum(),
            "incoming": incoming[k].sum(),
            "q_retained": r[k],
            "q_incoming": x[k],
            "total": q[k],
            "contrast": diff[k],
            "m": moment[k],
        }
        for k in range(n)
    ]
    i, j = np.triu_indices(n, 1)
    same = left[i] == left[j]
    spin = a["spatial_L"][i, j]
    restricted = a["corrected_L"][i, j]
    descriptors = {
        "distance": distance[i, j],
        "pbe": abs(moment[i] * moment[j]),
        "total": abs(q[i] * q[j]),
        "contrast": abs(diff[i] * diff[j]),
    }
    summary = []
    for group, count in ((True, 20), (False, 25)):
        keep = same == group
        if keep.sum() != count:
            raise ValueError("Check pair classes")
        u, v, y = i[keep], j[keep], abs(spin[keep])
        for name, values in descriptors.items():
            z = values[keep]
            one = np.mean(score(n, u, v, y, z))
            err = residual_map(u, v, z) @ y
            summary.append(
                {
                    "same": int(group),
                    "pairs": count,
                    "sign_flips": np.count_nonzero(spin[keep] * restricted[keep] < 0),
                    "descriptor": name,
                    "one": one,
                    "both": np.mean(abs(err)),
                }
            )
    return sites, summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source", type=Path, help="Directory of a verified 10H FCI calculation"
    )
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    from verify_state import verify

    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.source / "state.npz") as s:
        if s["rdm1"].shape != (14, 14) or "tau" in s:
            raise ValueError("Expected 10H FCI")
    verify(args.source, args.output, "state.npz")
    with np.load(args.source / "domains.npz") as arrays:
        sites, summary = contrast(arrays)
    write_csv(args.output / "spatial_sites.csv", sites)
    write_csv(args.output / "spatial_errors.csv", summary)
