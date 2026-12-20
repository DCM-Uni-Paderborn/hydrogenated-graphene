"""Reproduce the orbital, environment and exchange comparisons for the PRB study."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import SymLogNorm

from analyze import BLUE, GREY, HERE, MODEL, RED, geometry, plt, save
from domain_checks import model
from domains import analyze, spin_blocks, write_csv
from environment_scan import TWISTS, graph, network
from spin import moments

REF = HERE / "reference"
ENV = REF / "environment"
PAIR = ([4, 1], [8, 6])
TEAL = "#008578"


def orbital_terms(tag, arrays, gamma=None, spins=None, *, carbon_only=False):
    """Split W spectrally. Project each leg of the pair operator separately."""
    p, d, mask = (arrays[k] for k in ("P", "D", "nearest_mask"))
    n = len(mask) - 1
    _, _, _, nn, _, _ = geometry(n)
    occ, u = np.linalg.eigh(d)
    m = len(d)
    center = slice(m // 2 - 1, m // 2 + 1)
    w = occ * (2 - occ)
    if np.argsort(w)[-2:].tolist() not in ([m // 2 - 1, m // 2], [m // 2, m // 2 - 1]):
        raise ValueError("Check central occupations")
    pops = np.einsum("aij,ip,jp->ap", p, u, u) * w
    np.testing.assert_allclose(pops.sum(0), w, atol=1e-8, rtol=0)
    atom = pops.sum(1)
    q = (mask @ atom)[:-1]
    np.testing.assert_allclose(q, arrays["nearest_q"][:n], atol=1e-9, rtol=0)
    shell = (nn @ pops[:486]) / nn.sum(1)[:, None]
    inside = (mask @ pops)[:n, center].sum(1)
    z = shell[:, center].sum(1)
    mean = shell.sum(1)
    sites = [
        {
            "state": tag,
            "site": i + 1,
            "neighbors": nn[i].sum(),
            "q": q[i],
            "q_front": inside[i],
            "per_C": mean[i],
            "central_per_C": z[i],
            "other_per_C": mean[i] - z[i],
        }
        for i in range(n)
    ]
    if n == 10:
        print(
            tag,
            "site contrast, central share",
            mean[8] - mean[4],
            (z[8] - z[4]) / (mean[8] - mean[4]),
        )
    rows = []
    if gamma is not None:
        v = u[:, center]
        f = v @ v.T
        if carbon_only:
            mask = mask.copy()
            mask[:n] = False
            mask[:n, :486] = nn
            mask[-1] = ~mask[:n].any(0)
            q = mean * nn.sum(1)
        ds = (d / 2, d / 2) if spins is None else spins
        np.testing.assert_allclose(sum(ds), d, atol=1e-10, rtol=0)
        b = (mask @ p.reshape(len(p), -1)).reshape(n + 1, m, m)
        front = f @ b @ f
        k = moments(*ds, gamma, b, dual=True)[0]
        if not carbon_only:
            np.testing.assert_allclose(k, arrays["nearest_K"], atol=1e-9, rtol=0)
        kff = moments(*ds, gamma, front, dual=True)[0]
        # The remainder also contains matrix elements between the two spaces.
        allblocks = np.concatenate([front, b - front])
        blocks = moments(*ds, gamma, allblocks, dual=True)[0].reshape(
            2, n + 1, 2, n + 1
        )
        np.testing.assert_allclose(blocks.sum((0, 2)), k, atol=1e-9, rtol=0)
        np.testing.assert_allclose(blocks[0, :, 0, :], kff, atol=1e-10)
        for i, j in zip(*np.triu_indices(n, 1)):
            rows.append(
                {
                    "state": tag,
                    "i": i + 1,
                    "j": j + 1,
                    "K": k[i, j],
                    "Kff": kff[i, j],
                    "mixed": blocks[0, i, 1, j] + blocks[1, i, 0, j],
                    "remainder": blocks[1, i, 1, j],
                    "qprod": q[i] * q[j],
                    "K_per_product": k[i, j] / (q[i] * q[j]),
                }
            )
        print(tag, "K, frontier block", k[PAIR], kff[PAIR])
    return sites, rows, pops[:, center].sum(1)


def model_pairs(arrays):
    """Restore the frozen orbitals in both interacting and noninteracting spin products."""
    old = spin_blocks(10)
    with np.load(MODEL / "model_data/10H.npz") as f:
        c, a = f["core"], f["active"]
        d = 2 * c @ c.T + a @ arrays["D"] @ a.T
        d0 = 2 * (c @ c.T + a[:, :7] @ a[:, :7].T)
        M = old["nearest_mask"].astype(float)
        k = arrays["nearest_K"]

        def exchange(density):
            return (
                0.75 * np.diag(M @ np.diag(density))
                - 0.375 * M @ (density * density) @ M.T
            )

        wick = exchange(d)
        raw = k + wick
        raw0 = exchange(d0)
        np.testing.assert_allclose(raw, old["nearest_raw"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(raw.sum(1), 0, atol=1e-8)
        np.testing.assert_allclose(raw0.sum(1), 0, atol=1e-8)
        return [
            {
                "i": i + 1,
                "j": j + 1,
                "R": raw[i, j],
                "exchange": wick[i, j],
                "K": k[i, j],
                "R0": raw0[i, j],
                "delta": raw[i, j] - raw0[i, j],
            }
            for i, j in zip(*np.triu_indices(10, 1))
        ]


def held_out(tag, data):
    """Withhold both endpoints, including for the test of residual distance dependence."""
    _, _, left, _, _, r = geometry(10)
    q = data["nearest_q"][:10]
    L = data["nearest_L"]
    i, j = np.triu_indices(10, 1)
    rows = []
    for same in (True, False):
        select = (left[i] == left[j]) == same
        a, b = i[select], j[select]
        y = abs(L[a, b])
        prod = q[a] * q[b]
        for name, x in (
            ("product", [prod]),
            ("sum", [q[a] + q[b]]),
            ("distance", [r[a, b]]),
            ("product_distance", [prod, r[a, b]]),
        ):
            design = np.column_stack([np.ones(len(y)), *x])
            predictions = []
            for row, lo, hi in zip(design, a, b, strict=True):
                keep = (a != lo) & (b != lo) & (a != hi) & (b != hi)
                assert keep.sum() == (13 if same else 16)
                coef = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
                predictions.append(row @ coef)
            rows.append(
                {
                    "state": tag,
                    "same": int(same),
                    "descriptor": name,
                    "mae": np.mean(abs(predictions - y)),
                }
            )
    return rows


def summary(tag, arrays):
    n = len(arrays["sublattice"])
    i, j = np.triu_indices(n, 1)
    same = arrays["sublattice"][i] == arrays["sublattice"][j]
    out = []
    for name in ("nearest", "corrected", "spatial"):
        spin = arrays[name + "_L"]
        q = arrays[name + "_q"][:n]
        out.append(
            {
                "state": tag,
                "region": name,
                "coverage": q.sum() / arrays[name + "_q"].sum(),
                "expected_signs": np.count_nonzero(
                    np.where(same, 1, -1) * spin[i, j] > 0
                ),
                "L12": spin[0, 1],
                "L59": spin[4, 8] if n == 10 else "",
                "L27": spin[1, 6] if n == 10 else "",
            }
        )
    return out


def collect(out):
    rows, pairs, errors, checks = [], [], [], []
    with np.load(ENV / "lowdin.npz") as lowdin:
        for folder, n, filename in (
            ("4H", 4, "state.npz"),
            ("10H", 10, "state.npz"),
            ("10H_12A", 10, "state.npz"),
            ("10H_20_20", 10, "state.npz"),
            ("10H_20_20", 10, "fixed_5e-06.npz"),
        ):
            src = REF / folder
            with (
                np.load(src / "domains.npz") as data,
                np.load(src / filename) as sol,
            ):
                gamma = sol["rdm2"]
                fci = "tau" not in sol
                if filename == "state.npz":
                    np.testing.assert_allclose(data["D"], sol["rdm1"], atol=1e-9)
                    states = {folder: data}
                else:
                    # The tight solve uses the same orbitals but a new correlated density.
                    np.testing.assert_equal(float(sol["tau"]), 5e-6)
                    with np.load(src / "state.npz") as ref:
                        for key in ("h1", "eri", "inactive"):
                            np.testing.assert_array_equal(sol[key], ref[key])
                    states = {
                        folder + "_tight": analyze(
                            n,
                            data["P"],
                            sol["rdm1"],
                            (*sol["rdm1s"], gamma, float(sol["spin_square"])),
                        )[1]
                    }
                if folder in ("10H", "4H"):
                    states[folder + "_lowdin"] = analyze(
                        n,
                        lowdin[f"H{n}"],
                        sol["rdm1"],
                        (*sol["rdm1s"], gamma, float(sol["spin_square"])),
                    )[1]
                for name, arr in states.items():
                    s, k, z = orbital_terms(
                        name, arr, gamma if n == 10 else None, sol["rdm1s"]
                    )
                    checks.extend(summary(name, arr))
                    rows.extend(s)
                    pairs.extend(k)
                    if name in ("10H", "10H_20_20", "10H_20_20_tight"):
                        _, carbon, _ = orbital_terms(
                            name + "_C", arr, gamma, sol["rdm1s"], carbon_only=True
                        )
                        pairs.extend(carbon)
                    if n == 10 and fci:
                        errors.extend(held_out(name, arr))
                    if name == "10H":
                        frontier = z
    _, pi = model(10)
    with np.load(MODEL / "model_data/10H.npz") as f:
        s, k, _ = orbital_terms("pi", pi, f["gamma"])
    rows.extend(s)
    pairs.extend(k)
    full = model_pairs(pi)
    for name, table in (
        ("orbitals", rows),
        ("projections", pairs),
        ("model_spin", full),
        ("test_pairs", errors),
        ("partitions", checks),
    ):
        write_csv(out / (name + ".csv"), table)
    sites = [r for r in rows if r["state"] == "10H"]
    plot_projection(out, sites, pairs)
    return sites, frontier, full


def closed_walks(out):
    """Sum diagonal adjacency powers over the two carbon neighbors at each end."""
    net = network()
    extra = [0, 1, 2, 3, 5, 6, 7, 9]
    rows = []
    for label, sites in (
        ("pair", []),
        ("ten", extra),
        ("restore7", [j for j in extra if j != 6]),
        ("4+7", [3, 6]),
        ("4+10", [3, 9]),
    ):
        t, _, shells = graph(net, sites)
        neighbors = np.flatnonzero(shells[:2].any(0))
        adjacency = (t != 0).astype(np.int64)
        paths = np.eye(len(t), dtype=np.int64)[:, neighbors]
        for order in range(2, 11, 2):
            paths = adjacency @ paths
            counts = shells[:2, neighbors] @ (paths**2).sum(axis=0)
            if order < 10 or label not in ("ten", "4+7"):
                np.testing.assert_equal(counts[0], counts[1])
            else:
                np.testing.assert_array_equal(counts, [3308, 3299])
            rows.append(
                {"graph": label, "steps": order, "at5": counts[0], "at9": counts[1]}
            )
    write_csv(out / "walks.csv", rows)


def nonadditivity(out, k):
    """Compare the same B-site displacement at fixed A sites and matched twists."""
    # Axes are boundary, A host (1,2,3,4), B host (6,7,8,10).
    k = k.reshape(4, 4, 4)
    if not np.all(k < 0):
        raise ValueError("The reduction in magnitude requires negative K59 throughout")
    mean = k.mean(axis=0)
    delta = k[:, :, 3] - k[:, :, 1]
    delta = np.vstack((delta, delta.mean(axis=0)))
    np.testing.assert_allclose(delta[-1], mean[:, 3] - mean[:, 1], atol=1e-14)
    labels = ["(0,0)", "(1,0)", "(0,1)", "(1,1)", "Mean"]
    write_csv(
        out / "nonadditivity.csv",
        [
            {
                "boundary": label,
                **{f"delta_{u}": value for u, value in enumerate(row, start=1)},
                "delta_4_minus_3": row[3] - row[2],
            }
            for label, row in zip(labels, delta, strict=True)
        ],
    )
    centered = mean - mean.mean()
    residual = centered - centered.mean(axis=0) - centered.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(residual.sum(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(residual.sum(axis=1), 0, atol=1e-14)
    print("Ratio of mean changes, A4/A3", delta[-1, 3] / delta[-1, 2])
    print("Nonadditive fraction", np.sum(residual**2) / np.sum(centered**2))

    fig, (grid, ax) = plt.subplots(
        1, 2, figsize=(3.47, 1.82), width_ratios=(1, 1.1), layout="constrained"
    )
    strength = -1000 * mean
    grid.imshow(strength, cmap="Blues", vmin=0.15, vmax=1.05)
    for (i, j), value in np.ndenumerate(strength):
        grid.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=6.7,
            color="white" if value > 0.68 else "black",
        )
    grid.set(
        xticks=range(4),
        xticklabels=[6, 7, 8, 10],
        xlabel="Added B host",
        yticks=range(4),
        yticklabels=range(1, 5),
        ylabel="Added A host",
    )
    grid.tick_params(length=0)
    for spine in grid.spines.values():
        spine.set_visible(False)
    grid.set_title(r"(a)  $-10^3\overline{K}_{59}$", loc="left")

    ax.set_title(r"(b)  Move $7\to10$", loc="left")
    y = np.array([0, 1, 2, 3, 4.4])
    ax.axvline(0, ymax=0.82, color=GREY, lw=0.6)
    ax.axhline(3.7, color=GREY, lw=0.5, ls=":")
    ax.hlines(y, 1000 * delta[:, 2], 1000 * delta[:, 3], color=GREY, lw=1.1)
    for u, col, mark in ((3, BLUE, "|"), (4, RED, "s")):
        ax.plot(
            1000 * delta[:, u - 1],
            y,
            mark,
            ms=6 if u == 3 else 3.5,
            color=col,
            mew=1.4 if u == 3 else 0,
            label=f"$u={u}$",
        )
    ax.set(
        yticks=y,
        yticklabels=labels,
        ylim=(4.95, -1.6),
        xticks=[-0.3, 0, 0.3, 0.6],
        xlim=(-0.4, 0.82),
        xlabel=r"$10^3\Delta_u$",
    )
    ax.legend(
        loc="upper center",
        ncol=2,
        handlelength=0.7,
        handletextpad=0.35,
        columnspacing=0.9,
        borderaxespad=0,
        fontsize=6.6,
    )
    save(fig, out, "nonadditivity")


def response_controls(out, reference):
    """Keep twist and displacement paired when comparing parameter choices."""
    rows = []
    for label, m, interaction in (
        ("reference", 8, 5.94),
        ("weak", 8, 2.7),
        ("wide", 14, 5.94),
    ):
        if label == "reference":
            values = reference
        else:
            data = np.genfromtxt(ENV / f"{label}.csv", delimiter=",", names=True)
            a, b = ([3, 4], [7, 10]) if m == 14 else ([1, 2, 3, 4], [6, 7, 8, 10])
            expected = [[*t, i, j] for t in TWISTS for i in a for j in b]
            cols = ["anti1", "anti2", "extraA", "extraB"]
            np.testing.assert_array_equal(
                np.column_stack([data[x] for x in cols]), expected
            )
            for key, value in (("n", 4), ("m", m), ("U", interaction)):
                np.testing.assert_array_equal(data[key], value)
            if not (np.max(abs(data["S2"])) < 1e-7 and np.min(data["gap"]) > 1e-6):
                raise ValueError(f"Check total spin and window edges for {label}")
            values = {k: data[k].reshape(4, -1) for k in reference}
        width = 2 if m == 14 else 4
        k = values["K59"].reshape(4, width, width)
        if not np.all(k < 0):
            raise ValueError("Check sign convention for K59")
        # Last two rows are A=3,4. The B=7 column depends on the scan.
        col = 0 if m == 14 else 1
        delta = k[:, -2:, -1] - k[:, -2:, col]
        dd = delta[:, 1] - delta[:, 0]
        q = values["q9"].reshape(k.shape)[:, -1, [col, -1]]
        if not (np.all(dd > 0) and np.all(q[:, 0] > q[:, 1])):
            raise ValueError("Recheck the directions of the two responses")
        summary = dict(
            m=m,
            U=interaction,
            before=q[:, 0].mean(),
            after=q[:, 1].mean(),
            mean=dd.mean(),
            minimum=dd.min(),
            fraction="",
        )
        if width == 4:
            centered = k.mean(0) - k.mean()
            residual = centered - centered.mean(0) - centered.mean(1, keepdims=True)
            summary["fraction"] = (residual**2).sum() / (centered**2).sum()
        if label == "reference":
            loo = delta.sum(0) - delta
            ratios = loo[:, 1] / loo[:, 0]
            print("Leave-one-boundary-out ratios", ratios)
        rows.append(summary)
    write_csv(out / "response_controls.csv", rows)


def plot_environment(out):
    closed_walks(out)
    x, h, A, _, _, _ = geometry(10)
    data = np.genfromtxt(ENV / "uniform.csv", delimiter=",", names=True)
    assert len(data) == 18 and np.max(abs(data["S2"])) < 1e-7
    a = data[data["n"] == 4]
    np.testing.assert_array_equal(a["extraA"], np.repeat([1, 2, 3, 4], 4))
    np.testing.assert_array_equal(a["extraB"], np.tile([6, 7, 8, 10], 4))
    twists = np.genfromtxt(ENV / "twists.csv", delimiter=",", names=True).reshape(3, 16)
    assert np.max(abs(twists["S2"])) < 1e-7 and np.min(twists["gap"]) > 1e-6
    for theta, rows in zip(((1, 0), (0, 1), (1, 1)), twists, strict=True):
        for i, key in enumerate(("anti1", "anti2")):
            np.testing.assert_array_equal(rows[key], theta[i])
        for key in ("extraA", "extraB"):
            np.testing.assert_array_equal(rows[key], a[key])
    values = {k: np.vstack((a[k], twists[k])) for k in ("q5", "q9", "K59")}
    means = {k: v.mean(0) for k, v in values.items()}
    nonadditivity(out, values["K59"])
    response_controls(out, values)
    contrasts = values["q9"] - values["q5"]
    write_csv(
        out / "boundary_mean.csv",
        [
            {
                "extraA": row["extraA"],
                "extraB": row["extraB"],
                **{k: v[i] for k, v in means.items()},
                "min_contrast": contrasts[:, i].min(),
                "max_contrast": contrasts[:, i].max(),
                "favor9": np.count_nonzero(contrasts[:, i] > 0),
            }
            for i, row in enumerate(a)
        ],
    )
    z = 1000 * contrasts.mean(0).reshape(4, 4)
    fig, ax = plt.subplots(
        1, 3, figsize=(7.1, 2.1), width_ratios=[1.55, 1, 1.08], layout="constrained"
    )
    u, v, w = ax
    from extract import CELL

    hull = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]) @ CELL
    u.plot(*hull[:, :2].T, lw=0.6, c="#95a0a9")
    u.scatter(*x[:486, :2].T, s=2.3, c="#c9d1d6", lw=0)
    for sub, marker, col, lab in ((A, "o", BLUE, "A"), (~A, "s", RED, "B")):
        u.scatter(
            *x[h[sub], :2].T,
            s=18,
            marker=marker,
            c=col,
            lw=0.45,
            edgecolors="white",
            label=lab,
        )
    for i, offset in enumerate(
        [
            (-7, -3),
            (-7, 1),
            (0, -8),
            (8, 0),
            (-7, -2),
            (-7, 4),
            (1, 8),
            (0, -8),
            (7, -4),
            (0, 8),
        ]
    ):
        u.annotate(
            str(i + 1),
            x[h[i], :2],
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.6,
            weight="bold",
        )
    u.legend(loc="upper left", handletextpad=0.1)
    u.axis("off")
    u.set_aspect("equal")
    u.set_title("(a)   Fixed pair 5,9 and other hosts", loc="left")
    v.imshow(z, cmap="RdBu_r", norm=SymLogNorm(linthresh=1, vmin=-23, vmax=23))
    for (i, j), q in np.ndenumerate(z):
        v.text(
            j,
            i,
            f"{q:+.1f}".replace("-", "\N{MINUS SIGN}"),
            color="white" if abs(q) > 3 else "black",
            fontsize=6.9,
            ha="center",
            va="center",
        )
    v.set(
        xticks=range(4),
        xticklabels=[6, 7, 8, 10],
        yticks=range(4),
        yticklabels=range(1, 5),
        xlabel="Added B host",
        ylabel="Added A host",
    )
    v.set_title(r"(b)   $10^3\langle\bar q_9-\bar q_5\rangle$", loc="left")
    v.tick_params(length=0)
    for spine in v.spines.values():
        spine.set_visible(False)
    mesh = np.genfromtxt(ENV / "mesh.csv", delimiter=",", names=True)
    assert len(mesh) == 108
    for site, col, marker in (("5", BLUE, "o"), ("9", RED, "s")):
        for j, count in enumerate((2, 10)):
            vals = mesh[(mesh["hosts"] == count) & (mesh["eta"] == 0.1)]
            y = 1000 * vals["w" + site]
            w.plot(
                np.arange(3) + j * 3.7,
                y,
                marker=marker,
                c=col,
                ms=4.2,
                lw=1.1,
                mfc="white" if site == "9" else col,
                label="Site " + site if j == 1 else None,
            )
    w.axvline(2.85, lw=0.6, color=GREY, ls=":")
    for j, s in enumerate(("Pair", "Ten hosts")):
        w.text(1 + j * 3.7, 37, s, ha="center", fontsize=7)
    w.set(
        xticks=[0, 1, 2, 3.7, 4.7, 5.7],
        xticklabels=[1, 4, 8] * 2,
        ylim=(0, 40),
        xlabel=r"Mesh $N\times N$",
        ylabel=r"$10^3 w_i$ at 0.1 eV",
    )
    w.set_title("(c)   Spectral weight", loc="left")
    w.legend(
        fontsize=6.4,
        loc="lower center",
        ncol=2,
        handlelength=1,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    save(fig, out, "environment")
    plot_spectral(out, a, mesh, 1000 * contrasts.mean(0))


def plot_spectral(out, four, mesh, average):
    """Contrast at fixed pair separation, separated by mesh and energy scale."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.38), layout="constrained")
    baseline = 1000 * (four["q9"] - four["q5"])
    table = []
    settings = [
        (1, baseline, r"(a)   $\Gamma$ vs $\Gamma$"),
        (8, baseline, r"(b)   $\Gamma$ vs $8\times8$"),
        (8, average, r"(c)   Mean vs $8\times8$"),
    ]
    for idx, (ax, (N, weight, title)) in enumerate(zip(axes, settings, strict=True)):
        ax.axhline(0, color=GREY, lw=0.6)
        ax.axvline(0, color=GREY, lw=0.6)
        for eta, col, mark in ((0.1, BLUE, "o"), (0.2, RED, "s")):
            sel = mesh[
                (mesh["hosts"] == 4) & (mesh["mesh"] == N) & (mesh["eta"] == eta)
            ]
            for name in ("extraA", "extraB"):
                np.testing.assert_array_equal(sel[name], four[name])
            contrast = 1000 * (sel["w9"] - sel["w5"])
            same = np.count_nonzero(contrast * weight > 0)
            subset = sel["extraB"] != 7
            table.append(
                {
                    "mesh": N,
                    "boundaries": 4 if idx == 2 else 1,
                    "eta": eta,
                    "same": same,
                    "pearson": np.corrcoef(contrast, weight)[0, 1],
                    "without7": np.corrcoef(contrast[subset], weight[subset])[0, 1],
                }
            )
            ax.scatter(
                weight,
                contrast,
                marker=mark,
                edgecolor=col,
                s=14,
                facecolor=col if mark == "o" else "none",
                lw=0.8,
                label=f"{eta} eV",
            )
        ax.set_title(title, loc="left")
        ax.set_ylim(-8, 32)
        if idx == 2:
            ax.set(xlim=(-4.5, 24), xticks=[0, 5, 10, 15, 20])
            ax.set_xlabel(r"$10^3\langle\bar q_9-\bar q_5\rangle$")
        else:
            ax.set(xlim=(-9.5, 9.5), xticks=[-8, -4, 0, 4, 8])
            ax.set_xlabel(r"$10^3(\bar q_9-\bar q_5)$")
    axes[0].set_ylabel(r"$10^3(w_9-w_5)$")
    axes[0].legend(loc="upper left", handletextpad=0.15)
    write_csv(out / "spectral.csv", table)
    save(fig, out, "spectral")


def plot_orbitals(out, sites, front):
    x, h, _, nn, _, _ = geometry(10)
    xy = x[:486, :2] - x[h[[4, 8]], :2].mean(0)
    a, b = np.where(np.triu(np.linalg.norm(xy[:, None] - xy[None, :], axis=2) < 1.8, 1))
    fig, (u, v) = plt.subplots(1, 2, figsize=(7.0, 2.30), layout="constrained")
    u.add_collection(
        LineCollection(np.stack((xy[a], xy[b]), axis=1), linewidth=0.6, color="#b8c2c8")
    )
    keep = np.linalg.norm(xy, axis=1) < 8
    for k in (4, 8):
        keep[h[k]] = False
    dots = u.scatter(
        *xy[keep].T,
        s=43,
        c=front[:486][keep] * 1000,
        cmap="viridis",
        vmin=0,
        edgecolors="white",
        lw=0.4,
        zorder=3,
    )
    for k, col in [(4, BLUE), (8, RED)]:
        u.scatter(*xy[nn[k]].T, s=59, facecolors="none", edgecolor=col, lw=1, zorder=4)
        u.scatter(*xy[h[k]], s=110, c=col, marker="o" if k == 4 else "s", zorder=4)
        u.text(
            *xy[h[k]],
            str(k + 1),
            color="white",
            weight="bold",
            ha="center",
            va="center",
            fontsize=7.6,
            zorder=5,
        )
    u.set(xlim=(-5.8, 5.8), ylim=(-4.05, 4.05))
    u.set_aspect("equal")
    u.axis("off")
    u.set_title("(a)   Frontier contribution around the bond", loc="left")
    fig.colorbar(dots, ax=u, shrink=0.79, pad=0.02, label=r"$10^3 q_a^{\rm f}$")
    ix = np.arange(1, 11)
    first = np.array([r["central_per_C"] for r in sites]) * 1000
    rest = np.array([r["other_per_C"] for r in sites]) * 1000
    v.bar(ix, first, width=0.7, color=TEAL, label="Frontier pair")
    v.bar(ix, rest, bottom=first, width=0.7, color="#c3cdd5", label="Other orbitals")
    v.set(
        xticks=ix,
        xlabel="Host index",
        ylim=(0, 66),
        ylabel=r"Population per neighbor $10^3\bar q_i$",
    )
    v.set_title("(b)   Nearest carbon neighbors", loc="left")
    for k, col in [(4, BLUE), (8, RED)]:
        v.get_xticklabels()[k].set_color(col)
        v.get_xticklabels()[k].set_weight("bold")
    v.legend(ncol=2, loc="upper center", columnspacing=1.3, handlelength=1.2)
    save(fig, out, "frontier")


def plot_projection(out, sites, pairs):
    """Fractions of signed contractions, retaining the same pair order in both windows."""
    data = {}
    summary = []
    for tag in (
        "10H",
        "10H_20_20",
        "10H_20_20_tight",
        "10H_C",
        "10H_20_20_C",
        "10H_20_20_tight_C",
        "10H_lowdin",
        "10H_12A",
    ):
        sample = [p for p in pairs if p["state"] == tag]
        labels = [(p["i"], p["j"]) for p in sample]
        assert labels == [(i, j) for i in range(1, 11) for j in range(i + 1, 11)]
        f = np.array(
            [[p[k] / p["K"] for k in ("Kff", "mixed", "remainder")] for p in sample]
        )
        np.testing.assert_allclose(f.sum(axis=1), 1, atol=1e-8, rtol=0)
        data[tag] = f
        summary.append(
            dict(
                state=tag,
                median=np.median(f[:, 0]),
                over_half=np.sum(f[:, 0] > 0.5),
                pair59=f[labels.index((5, 9)), 0],
                pair27=f[labels.index((2, 7)), 0],
            )
        )
    write_csv(out / "frontier_shares.csv", summary)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.24), layout="constrained")

    def contrast(key):
        return sites[8][key] - sites[4][key]

    fraction = contrast("central_per_C") / contrast("per_C")
    ref = data["10H"]
    bars = 100 * np.vstack(
        (
            [fraction, 0, 1 - fraction],
            ref[labels.index((5, 9))],
            ref[labels.index((2, 7))],
        )
    )
    if np.min(bars) < 0:
        raise ValueError("Signed cancellation requires a different plot")
    left = np.zeros(3)
    for values, colour, name in zip(
        bars.T,
        [BLUE, "#d8893b", "#c5d0d6"],
        ["Frontier", "Mixed", "Remainder"],
        strict=True,
    ):
        a.barh(range(3), values, left=left, height=0.56, color=colour, label=name)
        left += values
    for i, x in enumerate(bars[:, 0]):
        a.text(
            x + 2 if x < 20 else x - 2,
            i,
            f"{x:.1f}%",
            va="center",
            ha="left" if x < 20 else "right",
            color="black" if x < 20 else "white",
        )
    a.set(
        xlim=(0, 100),
        ylim=(2.97, -0.5),
        yticks=range(3),
        yticklabels=[r"$\bar q_9-\bar q_5$", r"$K_{59}$", r"$K_{27}$"],
        xlabel="Contribution (%)",
    )
    a.set_title("(a)   Orbital decomposition, (14,14)", loc="left")
    a.legend(loc="lower center", ncol=3, handlelength=1, columnspacing=1.3)
    order = np.argsort(ref[:, 0])
    x = np.arange(1, 46)
    b.axhline(50, color=GREY, lw=0.6, ls="--")
    b.plot(
        x, 100 * ref[order, 0], "o", ms=4, color=BLUE, mfc="white", label="(14,14) FCI"
    )
    b.plot(
        x,
        100 * data["10H_20_20_tight"][order, 0],
        ".",
        ms=3.3,
        color=RED,
        label=r"(20,20) SCI, $\tau=5\times10^{-6}$",
    )
    for pair, offset in [((5, 9), (-26, 13)), ((2, 7), (-33, 1))]:
        i = labels.index(pair)
        b.annotate(
            "%d,%d" % pair,
            (int(np.where(order == i)[0][0]) + 1, 100 * ref[i, 0]),
            xytext=offset,
            textcoords="offset points",
            color=BLUE,
            arrowprops=dict(arrowstyle="-", lw=0.65, color=BLUE),
        )
    b.set(
        xlabel="Pair rank in (14,14) FCI",
        ylabel="Frontier contribution (%)",
        xticks=[1, 10, 20, 30, 40, 45],
        xlim=(0, 46),
        ylim=(-1, 60),
    )
    b.set_title("(b)   Spin cumulant, all 45 pairs", loc="left")
    b.legend(loc="upper left", bbox_to_anchor=(0, 0.85), handlelength=1)
    save(fig, out, "orbital_projection")


def plot_spin(out, full, periodic):
    fig, u = plt.subplots(figsize=(3.42, 1.87), layout="constrained")
    vals = [next(r for r in full if (r["i"], r["j"]) == ij) for ij in ((5, 9), (2, 7))]
    xx = np.arange(2)
    ex = -1000 * np.array([r["exchange"] for r in vals])
    k = -1000 * np.array([r["K"] for r in vals])
    u.barh(xx, ex, color="#bdcbd3", height=0.4, label="Exchange")
    u.barh(xx, k, left=ex, color=TEAL, height=0.4, label="Cumulant")
    u.plot(
        [-1000 * r["R0"] for r in vals],
        xx,
        "|",
        ms=17,
        mew=1.5,
        color="#242424",
        label=r"$U=0$",
    )
    u.set(
        yticks=xx,
        yticklabels=["5,9", "2,7"],
        ylim=(1.68, -0.52),
        xlabel=r"Full spin product $-10^3 C_{ij}$",
    )
    u.legend(loc="lower left", ncol=3, fontsize=6.8, columnspacing=1, handlelength=1.2)
    save(fig, out, "spin_channels")
    fig, v = plt.subplots(figsize=(3.42, 1.87), layout="constrained")
    for j, (n, pair) in enumerate(((4, (1, 2)), (10, (1, 4)))):
        a = np.genfromtxt(
            periodic / f"{n}H" / "spatial_terms.csv", delimiter=",", names=True
        )
        s = a[(a["i"] == pair[0]) & (a["j"] == pair[1])][0]
        y = np.array(
            [
                s["retained_retained"],
                s["incoming_incoming"],
                s["retained_incoming"] + s["incoming_retained"],
                s["spatial"],
            ]
        )
        np.testing.assert_allclose(y[:3].sum(), y[3], atol=1.0e-9)
        v.bar(
            np.arange(4) + 0.34 * (j - 0.5),
            y,
            width=0.33,
            color=[BLUE, RED][j],
            label=f"{n}H ({pair[0]},{pair[1]})",
        )
    v.axhline(0, color="black", lw=0.65)
    v.set(
        xticks=range(4),
        xticklabels=["Kept", "Added", "Cross", "Sum"],
        ylim=(-0.36, 0.27),
        ylabel=r"$L_{ij}$",
    )
    v.legend(loc="upper right", fontsize=7)
    save(fig, out, "cancellation")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--periodic",
        type=Path,
        default=Path("periodic"),
        help="Output directory from periodic_figures.py",
    )
    args = cli.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "axes.titlesize": 8.2,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
        }
    )
    sites, front, full = collect(out)
    plot_environment(out)
    plot_orbitals(out, sites, front)
    plot_spin(out, full, args.periodic)
