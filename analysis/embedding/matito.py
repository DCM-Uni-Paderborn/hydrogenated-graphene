"""Mulliken spin contractions from local_spin_matito.ipynb, cells 2, 4 and 5.

Original notebook SHA-256 81cde6d6e5b14d4a42a1fded3ff9fc377e545eb1d6c05797e797f05196a00909.
Only the original cumulant convention used in the replay is retained.
"""

import numpy as np


def make_cum2s(dm1a, dm1b, dm2aa, dm2ab, dm2bb):
    cum2aaaa = (
        dm2aa.copy()
        - np.einsum("ij,kl->ijkl", dm1a, dm1a)
        + np.einsum("jk,il->ijkl", dm1a, dm1a)
    )
    cum2bbbb = (
        dm2bb.copy()
        - np.einsum("ij,kl->ijkl", dm1b, dm1b)
        + np.einsum("jk,il->ijkl", dm1b, dm1b)
    )
    cum2aabb = dm2ab.copy() - np.einsum("ij,kl->ijkl", dm1a, dm1b)
    cum2baab = -1.0 * dm2ab.transpose(2, 1, 0, 3).copy() + np.einsum(
        "jk,il->ijkl", dm1a, dm1b
    )

    return cum2aaaa, cum2aabb, cum2bbbb, cum2baab


def SS_loc(idxA, dm1a, dm1b, dm2aa, dm2ab, dm2bb, mo_coeff, ovlp):

    if isinstance(mo_coeff, np.ndarray) and mo_coeff.ndim == 2:
        mo_coeff = (mo_coeff, mo_coeff)

    Ca = mo_coeff[0]
    Cb = mo_coeff[1]

    SAaa = Ca.T @ ovlp[:, idxA] @ Ca[idxA, :]
    SAbb = Cb.T @ ovlp[:, idxA] @ Cb[idxA, :]
    SAab = Ca.T @ ovlp[:, idxA] @ Cb[idxA, :]
    SAba = Cb.T @ ovlp[:, idxA] @ Ca[idxA, :]

    term_D = 0.75 * np.trace(
        dm1a @ SAaa + dm1b @ SAbb - dm1a @ SAaa @ dm1a - dm1b @ SAbb @ dm1b
    )

    term_Ds_1_aa = np.trace(dm1a @ SAaa @ dm1a @ SAaa)
    term_Ds_1_bb = np.trace(dm1b @ SAbb @ dm1b @ SAbb)
    term_Ds_1_ab = np.trace(dm1a @ SAab @ dm1b @ SAba)
    term_Ds_1_ba = np.trace(dm1b @ SAba @ dm1a @ SAab)

    term_Ds_1 = 0.5 * (term_Ds_1_aa + term_Ds_1_bb - term_Ds_1_ab - term_Ds_1_ba)
    term_Ds_2 = 0.25 * np.trace(dm1a @ SAaa - dm1b @ SAbb) ** 2

    cum2s = make_cum2s(dm1a, dm1b, dm2aa, dm2ab, dm2bb)

    term_cu_1 = 2.0 * np.einsum("ik,jl,lkij", SAbb, SAaa, cum2s[3])
    term_cu_2 = -1.0 * np.einsum("ik,jl,lkij", SAaa, SAaa, cum2s[0])
    term_cu_3 = -1.0 * np.einsum("ik,jl,lkij", SAbb, SAbb, cum2s[2])
    term_cu_4 = -4.0 * np.einsum("ik,jl,lkij", SAab, SAba, cum2s[1])

    term_cu = 0.25 * (term_cu_1 + term_cu_2 + term_cu_3 + term_cu_4)

    return term_Ds_1 + term_Ds_2 + term_D + term_cu


def SS_cor(idxA, idxB, dm1a, dm1b, dm2aa, dm2ab, dm2bb, mo_coeff, ovlp):

    if isinstance(mo_coeff, np.ndarray) and mo_coeff.ndim == 2:
        mo_coeff = (mo_coeff, mo_coeff)

    Ca = mo_coeff[0]
    Cb = mo_coeff[1]

    SAaa = Ca.T @ ovlp[:, idxA] @ Ca[idxA, :]
    SAbb = Cb.T @ ovlp[:, idxA] @ Cb[idxA, :]
    SAab = Ca.T @ ovlp[:, idxA] @ Cb[idxA, :]
    SAba = Cb.T @ ovlp[:, idxA] @ Ca[idxA, :]

    SBaa = Ca.T @ ovlp[:, idxB] @ Ca[idxB, :]
    SBbb = Cb.T @ ovlp[:, idxB] @ Cb[idxB, :]
    SBab = Ca.T @ ovlp[:, idxB] @ Cb[idxB, :]
    SBba = Cb.T @ ovlp[:, idxB] @ Ca[idxB, :]

    term_Ds_1_aa = np.trace(dm1a @ SBaa @ dm1a @ SAaa)
    term_Ds_1_bb = np.trace(dm1b @ SBbb @ dm1b @ SAbb)
    term_Ds_1_ab = np.trace(dm1a @ SBab @ dm1b @ SAba)
    term_Ds_1_ba = np.trace(dm1b @ SBba @ dm1a @ SAab)

    term_Ds_1 = 0.5 * (term_Ds_1_aa + term_Ds_1_bb - term_Ds_1_ab - term_Ds_1_ba)
    term_Ds_2 = (
        0.25 * np.trace(dm1a @ SAaa - dm1b @ SAbb) * np.trace(dm1a @ SBaa - dm1b @ SBbb)
    )

    cum2s = make_cum2s(dm1a, dm1b, dm2aa, dm2ab, dm2bb)
    term_cu_1 = 2.0 * np.einsum("ik,jl,lkij", SAbb, SBaa, cum2s[3])
    term_cu_2 = -1.0 * np.einsum("ik,jl,lkij", SAaa, SBaa, cum2s[0])
    term_cu_3 = -1.0 * np.einsum("ik,jl,lkij", SAbb, SBbb, cum2s[2])
    term_cu_4 = -4.0 * np.einsum("ik,jl,lkij", SAab, SBba, cum2s[1])
    term_cu = 0.25 * (term_cu_1 + term_cu_2 + term_cu_3 + term_cu_4)

    return term_Ds_1 + term_Ds_2 + term_cu
