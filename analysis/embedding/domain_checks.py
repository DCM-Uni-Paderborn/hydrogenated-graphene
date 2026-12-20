"""Compare matched periodic and lattice-model regions."""

import numpy as np

from domains import ROOT, analyze, geometry, regions, spin_blocks, write_csv


def model(n):
    src = ROOT / "spin_analysis"
    _, _, _, keep, *_ = geometry(n)
    with np.load(src / "model_data" / f"{n}H.npz") as data:
        a, da, db, g = (data[key] for key in ("active", "da", "db", "gamma"))
    p = np.zeros((486 + n, n + 4, n + 4))
    p[keep] = np.einsum("ai,aj->aij", a, a)
    rows, arrays = analyze(n, p, da + db, (da, db, g, 0))
    z = spin_blocks(n)
    for r in rows:
        key = r["region"]
        r["atoms"] -= 2 * n  # Only the surviving pi sites enter the model.
        if key != "spatial":
            np.testing.assert_array_equal(
                arrays[key + "_mask"][:, keep], z[key + "_mask"]
            )
            np.testing.assert_allclose(
                arrays[key + "_L"], z[key + "_local"], atol=1e-10, rtol=0
            )
    return rows, arrays


def compare(model_data, periodic, table, out):
    """Keep the periodic 1-RDM and model spin contraction distinct."""
    color, masks = regions(10)
    for data in (periodic, model_data):
        np.testing.assert_array_equal(data["sublattice"], color)
    i, j = np.triu_indices(10, 1)
    same = color[i] == color[j]
    other = ~same & ~(((i == 4) & (j == 8)) | ((i == 1) & (j == 6)))
    pairs = []
    for key, mask in masks.items():
        for data in (periodic, model_data):
            np.testing.assert_array_equal(data[key + "_mask"], mask)
        q = periodic[key + "_q"]
        spin = model_data[key + "_K"]
        x, y = q[i] * q[j], abs(spin[i, j])
        pairs.append(
            {
                "region": key,
                "q5q9": q[4] * q[8],
                "q2q7": q[1] * q[6],
                "K59": spin[4, 8],
                "K27": spin[1, 6],
                "same": np.corrcoef(x[same], y[same])[0, 1],
                "opposite": np.corrcoef(x[~same], y[~same])[0, 1],
                "opposite_without_both": np.corrcoef(x[other], y[other])[0, 1],
            }
        )
    write_csv(table, pairs)
    if out is None:
        return
    from analyze import BLUE, RED, plt, save

    plt.rcParams.update(
        {
            "font.size": 7.6,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 7,
            "axes.titlesize": 8.2,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(3.44, 1.98), layout="constrained")
    shown = [r for r in pairs if r["region"] not in ("archived", "spatial")]
    for ax, title, first, second, ylabel in zip(
        axes,
        ("(a)  Embedding", r"(b)  $\pi$ model"),
        ("q5q9", "K59"),
        ("q2q7", "K27"),
        (r"$q_i q_j$", r"$-K_{ij}$"),
        strict=True,
    ):
        ax.set_title(title, loc="left")
        for key, label, color, marker in (
            (second, "2,7", BLUE, "o"),
            (first, "5,9", RED, "s"),
        ):
            ax.plot(
                [abs(r[key]) for r in shown],
                color=color,
                marker=marker,
                markersize=3.0,
                lw=1.1,
                label=label,
            )
        ax.set_xticks(range(len(shown)), ["1st", "3", "6", "9", "12", "15", "All"])
        ax.set_xlabel(r"Cutoff ($\mathrm{\AA}$)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.tick_params(pad=2, length=2.5)
        ax.margins(x=0.07, y=0.1)
        ax.legend(
            loc="upper left",
            frameon=False,
            handlelength=1,
            handletextpad=0.3,
            fontsize=6.9,
            borderaxespad=0.1,
            labelspacing=0.2,
        )
    out.mkdir(exist_ok=True, parents=True)
    save(fig, out, "domains")
