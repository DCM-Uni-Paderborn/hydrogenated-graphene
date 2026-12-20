"""Draw the CP2K density update and the energy changes of the three periodic runs."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from analyze import BLUE, GREY, HERE, RED, plt, save
from domains import write_csv
from verify_state import embedding_steps, periodic


def cycle(ax):
    """Show the two directions of the socket exchange and the local analysis."""
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))

    def label(x, y, text, **kw):
        ax.text(x, y, text, ha="center", va="center", **kw)

    def transfer(y, text, color, *, back=False, once=False):
        left, right = 0.106, 0.894
        start, end = (right, left) if back else (left, right)
        ax.plot(start, y, "o", ms=3.5, color=color)
        ax.annotate(
            "",
            xy=(end, y),
            xytext=(start, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=1.05,
                mutation_scale=10,
                ls="--" if once else "-",
                shrinkA=0,
                shrinkB=0,
            ),
        )
        label(0.5, y + 0.067, text, color=color, fontsize=8.1)

    ax.add_patch(Rectangle((0.01, 0.258), 0.98, 0.418, fc="#f0f3f5", ec="none"))
    for x, name, color in [(0.106, "CP2K", BLUE), (0.894, "PySCF", RED)]:
        label(x, 0.949, name, weight="bold", color=color, fontsize=9.6)
        ax.plot([x, x], [0.892, 0.296], lw=0.85, color=color)

    transfer(
        0.745, r"Two-electron integrals $(pq|rs)_{\rm lr}$ (once)", BLUE, once=True
    )
    label(0.5, 0.611, "Each embedding step", weight="bold", fontsize=7.6)
    transfer(0.463, r"One-electron matrix $h[d]$ and offset $E_{\rm I}[d]$", BLUE)
    transfer(0.31, r"1-RDM $d'$ and active energy $E_{\rm A}$", RED, back=True)

    # The two-particle density never traverses the embedding socket.
    ax.annotate(
        "",
        xy=(0.894, 0.095),
        xytext=(0.894, 0.299),
        arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.9, shrinkB=0),
    )
    label(0.5, 0.174, "Spin analysis at convergence", weight="bold", fontsize=7.6)
    label(
        0.5,
        0.064,
        r"1-RDM $d'$ and 2-RDM $\Gamma'\ \longrightarrow\ L_{ij}$",
        color=RED,
        fontsize=8.1,
    )


def convergence(ax, ref):
    ax.axhline(1e-6, color=GREY, ls="--", lw=0.8, zorder=0)
    rows = []
    for case, n, m, solver, color, marker in (
        ("4H", 4, 8, "FCI", BLUE, "s"),
        ("10H", 10, 14, "FCI", RED, "o"),
        ("10H_20_20", 10, 20, "SCI", "#008578", "^"),
    ):
        log = (ref / case / "periodic.txt").read_text()
        periodic(log, n, m)
        step, energy, change = np.array(embedding_steps(log), dtype=float).T
        np.testing.assert_array_equal(step, np.arange(1, len(step) + 1))
        # Step one refers to the mean-field reference, not a previous CI state.
        delta = change[1:]
        np.testing.assert_allclose(np.diff(energy), delta, rtol=0.005, atol=1e-10)
        if np.any(np.abs(delta[:-1]) <= 1e-6) or abs(delta[-1]) > 1e-6:
            raise ValueError(f"Unexpected stopping step for {case}")
        selected = solver == "SCI"
        ax.semilogy(
            step[1:],
            abs(delta),
            marker=marker,
            color=color,
            ms=3.5 if selected else 6,
            mfc=color if selected else "white",
            ls=":" if selected else "-",
            label=f"{n}H  ({m},{m}) {solver}",
        )
        rows.extend(
            {"case": case, "step": int(k), "change_ha": de}
            for k, de in zip(step[1:], delta, strict=True)
        )
    ax.set(
        xlabel="Embedding step",
        ylabel=r"$|E_k-E_{k-1}|$ (hartree)",
        xticks=range(2, 7),
        xlim=(1.87, 6.12),
        ylim=(4e-9, 0.12),
    )
    ax.set_yticks(10.0 ** np.arange(-8, 0, 2))
    ax.legend(
        loc="lower left",
        fontsize=6.9,
        frameon=False,
        handlelength=1.6,
        handletextpad=0.5,
        borderaxespad=0,
        labelspacing=0.24,
    )
    return rows


def build(out):
    out.mkdir(parents=True)
    plt.rcParams.update(
        {
            "font.size": 7.6,
            "pdf.fonttype": 42,
            "axes.titlesize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.1,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )
    fig, a = plt.subplots(figsize=(3.6, 2.03))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.06, top=0.98)
    cycle(a)
    save(fig, out, "embedding_cycle")
    fig, b = plt.subplots(figsize=(3.4, 2.1), layout="constrained")
    write_csv(out / "steps.csv", convergence(b, HERE / "reference"))
    save(fig, out, "convergence")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    build(cli.parse_args().output)
