"""Geometry and plotting routines for the periodic reference states."""

import csv

import matplotlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

from extract import CELL, CENTERS, HERE, SHIFTS, coords

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

MODEL = HERE.parents[1] / "spin_analysis"
BLUE = "#005978"
RED = "#b63817"
GREY = "#596273"


def rows(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def geometry(n):
    xyz = coords(n)
    r = np.minimum.reduce([cdist(xyz[:486], xyz + t) for t in SHIFTS])
    hosts = np.argmin(r[:, 486:], axis=0)
    bonds = (r[:, :486] < 1.8) & (r[:, :486] > 0)
    assert np.all(bonds.sum(1) == 3)
    level = shortest_path(csr_matrix(bonds), directed=False, indices=0, unweighted=True)
    colors = level.astype(int) % 2
    assert np.all(colors[bonds.nonzero()[0]] != colors[bonds.nonzero()[1]])
    idx = colors[hosts] == colors[hosts[0]]
    assert idx.sum() == n // 2
    nn = bonds[hosts].copy()
    nn[:, hosts] = False
    rad = r[hosts].min(axis=0)
    rad[486:] = 0
    return xyz, hosts, idx, nn, rad, r[np.ix_(hosts, hosts)]


def check_centers(n, sites, nn):
    path = HERE / "inputs" / f"{n}H_{CENTERS}.dat"
    for i, line in enumerate(path.read_text().splitlines()):
        spans = [list(map(int, p.split(".."))) for p in line.split()]
        assert spans[0] == [486 * 29 + 14 * i + 1, 486 * 29 + 14 * (i + 1)]
        assert {(a - 1) // 29 for a, b in spans[1:]} == {
            sites[i],
            *np.flatnonzero(nn[i]),
        }
        assert all((a - 1) % 29 == 0 and b - a == 28 for a, b in spans[1:])
    assert not np.any(nn.sum(axis=0) > 1)


def transfer_metrics(pairs):
    """Use only the six 4H spin terms to set the two scales, then freeze them."""
    results = []
    for same in (1, 0):
        subset = [row for row in pairs if row["same"] == same]
        train = np.array([row["nH"] == 4 for row in subset])
        x = np.array([row["qi"] * row["qj"] for row in subset])
        y = np.abs([row["spin"] for row in subset])
        assert train.sum() == (2 if same else 4)
        assert (~train).sum() == (20 if same else 25)
        slope = (x[train] @ y[train]) / (x[train] @ x[train])
        baseline = y[train].mean()
        results.append(
            {
                "same": same,
                "slope_4H": slope,
                "mean_4H": baseline,
                "mae_10H": np.mean(abs(y[~train] - slope * x[~train])),
                "baseline_mae_10H": np.mean(abs(y[~train] - baseline)),
            }
        )
    return results


def check_model(n, sites, left, nn, q):
    with np.load(MODEL / f"model_data/{n}H.npz") as f:
        a, d = f["active"], f["da"] + f["db"]
    z = np.einsum("ip,pq,iq->i", a, 2 * d - d @ d, a)
    from domains import spin_blocks

    f = spin_blocks(n)
    keep = f["pi_carbon_indices"].astype(int) - 1
    np.testing.assert_array_equal(keep, np.setdiff1d(np.arange(486), sites))
    np.testing.assert_array_equal(f["sublattice"] == f["sublattice"][0], left)
    np.testing.assert_array_equal(f["carbon_indices"] - 1, sites)
    for scope in ("nearest", "corrected"):
        pop = (
            nn[:, keep] @ z
            if scope == "nearest"
            else np.bincount(f["corrected_owner"] - 1, weights=z)
        )
        pop = np.r_[pop, z.sum() - pop.sum()]
        np.testing.assert_allclose(
            f[scope + "_cumulant"].sum(axis=1), -0.375 * pop, atol=1.0e-8, rtol=0
        )
        m = f[scope + "_local"][:n, :n][np.ix_(left, ~left)]
        print(scope, m.mean(), -m.sum())
    near = nn[:, keep].any(0)
    print(
        "model",
        z.sum(),
        z[near].sum() / z.sum(),
        "matched embedding",
        q[keep][near].sum() / q[keep].sum(),
        "correlations",
        np.corrcoef(z, q[keep])[0, 1],
        np.corrcoef(z[~near], q[keep][~near])[0, 1],
    )


def save(fig, out, name):
    fig.savefig(
        out / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def figures(out, primary, pairs, spectra):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.borderaxespad": 0.15,
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.38), layout="constrained")
    cell = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]) @ CELL
    for p, n, letter in zip(ax, (4, 10), "ab"):
        xyz, sites, left, rad, z = primary[n]
        p.plot(*cell[:, :2].T, color="#8d9ba4", lw=0.6)
        dots = p.scatter(
            *xyz[:486, :2].T,
            s=11,
            c=z[:486],
            norm=LogNorm(0.0007, 0.070),
            cmap="viridis",
            edgecolors="none",
        )
        for idx, c, marker, lbl in [(left, "white", "o", "A"), (~left, RED, "s", "B")]:
            p.scatter(
                *xyz[sites[idx], :2].T,
                marker=marker,
                s=28,
                edgecolor="black" if lbl == "A" else "white",
                linewidth=0.85,
                facecolor=c,
                label=lbl,
            )
        if n == 10:
            for i, dx, dy in [
                (2, -0.4, 6.4),
                (7, 1.3, 6.1),
                (5, -4.0, -4.9),
                (9, 2.8, -5.7),
            ]:
                x, y = xyz[sites[i - 1], :2]
                p.annotate(
                    str(i),
                    (x, y),
                    xytext=(x + dx, y + dy),
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    bbox={"fc": "white", "ec": "none", "pad": 0.3},
                    arrowprops={
                        "arrowstyle": "-",
                        "lw": 0.65,
                        "color": ".1",
                        "shrinkB": 3,
                    },
                )
        else:
            p.legend(
                loc="upper left",
                ncols=1,
                bbox_to_anchor=(0, 0.84),
                handletextpad=0.1,
                labelspacing=0.25,
            )
        p.set_title(f"({letter})  {n}H", loc="left", pad=-7)
        p.set_aspect("equal")
        p.axis("off")
    cb = fig.colorbar(dots, ax=ax, aspect=21, pad=0.012, shrink=0.8)
    cb.set_ticks(
        [0.001, 0.003, 0.01, 0.03, 0.06],
        labels=["0.001", "0.003", "0.010", "0.030", "0.060"],
    )
    cb.ax.minorticks_off()
    cb.set_label("Carbon population $q_a$", labelpad=4)
    save(fig, out, "populations")
    fig, ax = plt.subplots(
        1, 2, figsize=(3.42, 1.85), layout="constrained", sharey=True
    )
    ax[1].plot([0, 1], [0, 1], "--", lw=0.8, color=GREY)
    for n, c, style in [(4, BLUE, "-"), (10, RED, "--")]:
        _, _, _, rad, z = primary[n]
        idx = np.argsort(rad, kind="stable")
        y = np.cumsum(z[idx]) / z.sum()
        for k, x in enumerate((rad[idx], np.arange(1, len(idx) + 1) / len(idx))):
            ax[k].step(x, y, where="post", c=c, ls=style, lw=1.2, label=f"{n}H")
    ax[0].set(
        xlim=(0, 15),
        ylim=(0, 1.03),
        xticks=[0, 5, 10, 15],
        xlabel=r"Radius ($\mathrm{\AA}$)",
        ylabel="Weight fraction",
    )
    ax[1].set(xlabel="Atom fraction", xticks=[0, 0.5, 1], xlim=(0, 1))
    ax[0].legend(loc="lower right")
    ax[0].set_title("(a)  Distance", loc="left")
    ax[1].set_title("(b)  Coverage", loc="left")
    save(fig, out, "extent")
    fig, ax = plt.subplots(
        1, 2, figsize=(3.43, 1.95), layout="constrained", sharey=True
    )
    for flag, c, marker, label in [(1, BLUE, "o", "Same"), (0, RED, "s", "Opposite")]:
        pts = [p for p in pairs if p["same"] == flag and p["nH"] == 10]
        y = np.array([abs(p["spin"]) for p in pts]) * 1000
        for panel, x in enumerate(
            ([p["distance"] for p in pts], [p["qi"] * p["qj"] * 1000 for p in pts])
        ):
            p = ax[panel]
            p.scatter(
                x,
                y,
                c=c,
                s=14,
                marker=marker,
                edgecolor="white",
                linewidth=0.35,
                label=label,
                zorder=3,
            )
            if panel:
                a = np.array([min(x), max(x)])
                p.plot(
                    a,
                    np.polyval(np.polyfit(x, y, 1), a),
                    c=c,
                    lw=0.8,
                    ls="--" if flag else "-",
                )
            else:
                for pt, u, v in zip(pts, x, y):
                    if (pt["i"], pt["j"]) in [(2, 7), (5, 9)]:
                        p.annotate(
                            f"{pt['i']},{pt['j']}",
                            (u, v),
                            xytext=(1, 5),
                            textcoords="offset points",
                            ha="left",
                            fontsize=6.7,
                        )
    ax[0].set(
        xlim=(0, 23),
        xticks=[0, 10, 20],
        ylim=(0, 32),
        yticks=[0, 10, 20, 30],
        ylabel=r"$10^3 |L_{ij}|$",
        xlabel=r"$R_{ij}$ ($\mathrm{\AA}$)",
    )
    upper = (
        38 if any(p["nH"] == 10 and p["qi"] * p["qj"] > 0.033 for p in pairs) else 34
    )
    ax[1].set(xlim=(0, upper), xticks=[0, 10, 20, 30], xlabel=r"$10^3 q_i q_j$")
    ax[1].legend(
        loc="upper left",
        handlelength=1,
        handletextpad=0.1,
        labelspacing=0.15,
        fontsize=6.6,
    )
    ax[0].set_title("(a)  Separation", loc="left")
    ax[1].set_title("(b)  Local weight", loc="left")
    save(fig, out, "defect_pairs")
    fig, ax = plt.subplots(
        1, 2, figsize=(3.44, 1.98), layout="constrained", sharey=True
    )
    for panel, n in enumerate([4, 10]):
        k = ax[panel]
        occ, no = spectra[n]
        x = np.arange(len(no)) - len(no) // 2 + 0.5
        k.axhline(1, lw=0.6, c=".6", ls=":")
        k.plot(
            x, occ, "s--", markerfacecolor="white", ms=3.0, lw=0.8, c=RED, label="SCF"
        )
        k.plot(x, no, "o-", c=BLUE, ms=2.8, lw=0.9, label="Embedded")
        k.set(
            ylim=(-0.09, 2.1),
            yticks=[0, 1, 2],
            xlabel="Rank from center",
            xticks=[-n // 2 - 1, 0, n // 2 + 1],
        )
        k.set_title(f"({'ab'[panel]})  {n}H", loc="left")
    ax[0].set_ylabel("Occupation")
    ax[1].legend(
        loc="upper right",
        fontsize=6.3,
        handlelength=1.1,
        labelspacing=0.15,
        handletextpad=0.3,
    )
    save(fig, out, "occupations")
