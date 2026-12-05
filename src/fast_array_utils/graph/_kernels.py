# SPDX-License-Identifier: MPL-2.0
r"""The summation kernels.

Each kernel returns, per feature (or column pair) and permutation row, the sums the statistics are built from:

.. math::

    q = \sum_{ij} w_{ij} x_i y_j, \quad l_1 = \sum_i x_i d_i, \quad l_2 = \sum_i x_i^2 d_i

with :math:`d` = row sums + column sums (``y = x`` for Moran’s I and Geary’s C).
The last axis of every output holds ``(q, |q| terms, l1, |l1| terms, l2, Geary numerator)``;
the absolute terms only set the tie tolerance.
Every parallel task owns fixed output slots and sums in a fixed order, so results don’t depend on the thread count.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np

from ..numba import njit


if TYPE_CHECKING:
    from numpy.typing import NDArray


__all__ = [
    "GEARY",
    "L1",
    "L1_ABS",
    "L2",
    "N_SUMS",
    "Q_ABS",
    "Q",
    "block_from_csc",
    "block_from_dense",
    "dense_observed",
    "dense_permuted",
    "inverse",
    "sparse_sums",
    "sum_chunks",
]


Q, Q_ABS, L1, L1_ABS, L2, GEARY = range(6)
"""Slots of the sums per feature and permutation row: q, its absolute terms, l1, its absolute terms, l2, Geary’s numerator."""
N_SUMS = 6
FILL_ROWS = 4096
"""Rows per task when a dense block is filled from CSC columns."""
WORD_SHIFT = 6
"""The occupancy bitmap has 2**WORD_SHIFT = 64 bits per word: position j is bit ``j & WORD_MASK`` of word ``j >> WORD_SHIFT``."""
WORD_MASK = 63


@numba.njit(nogil=True, cache=True)
def _sparse_feature(  # noqa: PLR0917 (numba: flat positional arguments only)
    tptr: NDArray[np.integer],
    tind: NDArray[np.integer],
    tdat: NDArray[np.float64],
    diag: NDArray[np.float64],
    degree: NDArray[np.float64],
    pos: NDArray[np.int64],
    xv: NDArray[np.floating],
    y: NDArray[np.floating],
    mark: NDArray[np.uint64],
    span: NDArray[np.int64],
    dpos: NDArray[np.float64],
    with_abs: bool,  # noqa: FBT001 (numba: flat positional arguments only)
) -> tuple[float, float, float, float, float]:
    """Sum one sparse feature whose non-zeros xv sit at graph positions pos; return (q, |q|, l1, |l1|, l2).

    ``y`` holds the values by position while it runs (stale entries elsewhere are never read);
    ``mark`` is a bitmap of the occupied positions, small enough to stay in cache,
    so a neighbour is only read from ``y`` when it holds a value (a zero neighbour adds exactly +0.0).
    """
    m = pos.shape[0]
    # phase 1: place the values, mark their positions, gather each position's row bounds and degree
    for t in range(m):
        j = pos[t]
        y[j] = xv[t]
        mark[j >> WORD_SHIFT] |= np.uint64(1) << np.uint64(j & WORD_MASK)
        span[t, 0] = tptr[j]
        span[t, 1] = tptr[j + 1]
        dpos[t] = degree[j]

    # phase 2: sum over the marked neighbours of each position
    q = qa = l1 = la = l2 = 0.0
    for t in range(m):
        xj = np.float64(xv[t])  # float32 input: square it in float64
        acc = diag[pos[t]] * xj
        acca = abs(acc)
        for e in range(span[t, 0], span[t, 1]):
            k = tind[e]
            if mark[k >> WORD_SHIFT] & (np.uint64(1) << np.uint64(k & WORD_MASK)):
                v = tdat[e] * y[k]
                acc += v
                if with_abs:
                    acca += abs(v)
        dj = dpos[t]
        q += xj * acc
        l1 += xj * dj
        l2 += xj * xj * dj
        if with_abs:
            qa += abs(xj) * acca
            la += abs(xj) * dj

    # phase 3: clear the bitmap (y keeps stale values; they are never read unmarked)
    for t in range(m):
        mark[pos[t] >> WORD_SHIFT] = 0
    return q, qa, l1, la, l2


@njit
def sparse_sums(  # noqa: PLR0917 (numba: flat positional arguments only)
    tptr: NDArray[np.integer],
    tind: NDArray[np.integer],
    tdat: NDArray[np.float64],
    diag: NDArray[np.float64],
    degree: NDArray[np.float64],
    cptr: NDArray[np.integer],
    cind: NDArray[np.integer],
    cval: NDArray[np.floating],
    feats: NDArray[np.int64],
    perms: NDArray[np.int32],
    chunk: int,
    with_abs: bool,  # noqa: FBT001 (numba: flat positional arguments only)
    out: NDArray[np.float64],
) -> None:
    """Sum every listed sparse feature f under every permutation row p into ``out[p, f]``, over the pair graph.

    Cell c sits at graph position ``perms[p, c]``. Tasks are (row, chunk of features) pairs, and each (p, f) is summed
    by one task in a fixed order, so the chunk size (picked from the thread count) never changes a bit.
    """
    n_rows, n = perms.shape
    n_feats = feats.shape[0]
    n_chunks = (n_feats + chunk - 1) // chunk
    longest = 1
    for f in feats:
        longest = max(longest, cptr[f + 1] - cptr[f])

    for task in numba.prange(n_rows * n_chunks):
        p = task // n_chunks
        first = (task % n_chunks) * chunk
        y = np.empty(n, cval.dtype)  # the input's own dtype: exact, and half the cache for float32
        mark = np.zeros((n >> WORD_SHIFT) + 1, np.uint64)
        buf = np.empty(longest, np.int64)
        span = np.empty((longest, 2), np.int64)
        dpos = np.empty(longest)
        for k in range(first, min(n_feats, first + chunk)):
            f = feats[k]
            lo, hi = cptr[f], cptr[f + 1]
            pos = buf[: hi - lo]
            for t in range(hi - lo):
                pos[t] = perms[p, cind[lo + t]]
            r = _sparse_feature(tptr, tind, tdat, diag, degree, pos, cval[lo:hi], y, mark, span, dpos, with_abs and p == 0)
            for j in range(GEARY):
                out[p, f, j] = r[j]
            out[p, f, GEARY] = r[L2] - 2.0 * r[Q]


@njit
def inverse(perms: NDArray[np.int32], inv: NDArray[np.int32]) -> None:
    """Invert each permutation row: ``inv[p, perms[p, c]] = c`` (graph position → cell)."""
    for p in numba.prange(perms.shape[0]):
        for c in range(perms.shape[1]):
            inv[p, perms[p, c]] = c


@njit
def dense_permuted(  # noqa: PLR0917 (numba: flat positional arguments only)
    ptr: NDArray[np.integer],
    ind: NDArray[np.integer],
    dat: NDArray[np.float64],
    diag: NDArray[np.float64],
    degree: NDArray[np.float64],
    xb: NDArray[np.floating],
    yb: NDArray[np.floating],
    xm: NDArray[np.float64],
    ym: NDArray[np.float64],
    centred: bool,  # noqa: FBT001 (numba: flat positional arguments only)
    inv: NDArray[np.int32],
    part: NDArray[np.float64],
) -> None:
    r"""Sum columns of xb paired with columns of yb under permutation rows, per chunk of graph rows.

    ``part[p, k, :, c]`` = (q, 0, l1, 0, l2, 0) of column c over row chunk k, where graph position i holds cell
    ``inv[p, i]``, and the graph is W itself (diag = 0) or the pair graph S with W’s diagonal.
    Values are read in the input dtype and centred in float64 (``float64(v) - mean``), which is exact;
    ``centred=False`` (zero means) skips the subtraction.
    Chunks are fixed-size tasks, so the partials (and their ordered sum, :func:`sum_chunks`) don’t depend on threads.
    """
    n_rows, n = inv.shape
    g = xb.shape[1]
    n_chunks = part.shape[1]
    rows = -(-n // n_chunks)
    for task in numba.prange(n_rows * n_chunks):
        p = task // n_chunks
        k = task % n_chunks
        lag = np.empty(g)
        own = np.empty(g)
        acc = np.zeros((N_SUMS, g))
        for i in range(k * rows, min(n, (k + 1) * rows)):
            a = inv[p, i]
            d = diag[i]
            for c in range(g):
                own[c] = np.float64(xb[a, c]) - xm[c]
                lag[c] = d * (np.float64(yb[a, c]) - ym[c])
            if centred:
                for e in range(ptr[i], ptr[i + 1]):
                    w = dat[e]
                    r = inv[p, ind[e]]
                    for c in range(g):
                        lag[c] += w * (np.float64(yb[r, c]) - ym[c])
            else:
                for e in range(ptr[i], ptr[i + 1]):
                    w = dat[e]
                    r = inv[p, ind[e]]
                    for c in range(g):
                        lag[c] += w * np.float64(yb[r, c])
            di = degree[i]
            for c in range(g):
                xa = own[c]
                acc[Q, c] += xa * lag[c]
                acc[L1, c] += xa * di
                acc[L2, c] += xa * xa * di
        part[p, k] = acc


@numba.njit(inline="always", nogil=True, cache=True)
def _row_lag(  # noqa: PLR0917 (numba: flat positional arguments only)
    ptr: NDArray[np.integer],
    ind: NDArray[np.integer],
    dat: NDArray[np.float64],
    d: float,
    yb: NDArray[np.floating],
    ym: NDArray[np.float64],
    pos: NDArray[np.int32],
    i: int,
    lag: NDArray[np.float64],
) -> None:
    """Set ``lag`` to graph row i’s weighted sum of the centred y values, the diagonal term first."""
    a = pos[i]
    for c in range(lag.shape[0]):
        lag[c] = d * (np.float64(yb[a, c]) - ym[c])
    for e in range(ptr[i], ptr[i + 1]):
        w = dat[e]
        r = pos[ind[e]]
        for c in range(lag.shape[0]):
            lag[c] += w * (np.float64(yb[r, c]) - ym[c])


@numba.njit(inline="always", nogil=True, cache=True)
def _row_lag_abs(  # noqa: PLR0917 (numba: flat positional arguments only)
    ptr: NDArray[np.integer],
    ind: NDArray[np.integer],
    dat: NDArray[np.float64],
    d: float,
    yb: NDArray[np.floating],
    ym: NDArray[np.float64],
    pos: NDArray[np.int32],
    i: int,
    laga: NDArray[np.float64],
) -> None:
    """As :func:`_row_lag`, summing the terms’ absolute values (for the tie tolerance)."""
    a = pos[i]
    for c in range(laga.shape[0]):
        laga[c] = abs(d * (np.float64(yb[a, c]) - ym[c]))
    for e in range(ptr[i], ptr[i + 1]):
        w = dat[e]
        r = pos[ind[e]]
        for c in range(laga.shape[0]):
            laga[c] += abs(w * (np.float64(yb[r, c]) - ym[c]))


@numba.njit(inline="always", nogil=True, cache=True)
def _row_geary(  # noqa: PLR0917 (numba: flat positional arguments only)
    ptr: NDArray[np.integer],
    ind: NDArray[np.integer],
    dat: NDArray[np.float64],
    yb: NDArray[np.floating],
    ym: NDArray[np.float64],
    pos: NDArray[np.int32],
    i: int,
    own: NDArray[np.float64],
    gnum: NDArray[np.float64],
) -> None:
    """Add graph row i’s terms :math:`w_{ij} (x_i - y_j)^2` to Geary’s numerator ``gnum``."""
    for e in range(ptr[i], ptr[i + 1]):
        w = dat[e]
        r = pos[ind[e]]
        for c in range(own.shape[0]):
            dd = own[c] - (np.float64(yb[r, c]) - ym[c])
            gnum[c] += w * dd * dd


@njit
def dense_observed(  # noqa: PLR0917 (numba: flat positional arguments only)
    ptr: NDArray[np.integer],
    ind: NDArray[np.integer],
    dat: NDArray[np.float64],
    diag: NDArray[np.float64],
    degree: NDArray[np.float64],
    xb: NDArray[np.floating],
    yb: NDArray[np.floating],
    xm: NDArray[np.float64],
    ym: NDArray[np.float64],
    geary: bool,  # noqa: FBT001 (numba: flat positional arguments only)
    with_abs: bool,  # noqa: FBT001 (numba: flat positional arguments only)
    pos: NDArray[np.int32],
    part: NDArray[np.float64],
) -> None:
    r"""Sum the observed arrangement (graph position i holds cell ``pos[i]``), with only the terms the statistic needs.

    As :func:`dense_permuted`, except that ``geary`` replaces q by Geary’s numerator summed directly as
    :math:`\sum w_{ij} (x_i - y_j)^2`, which is exactly 0 when every edge joins equal values (:math:`l_2 - 2q` misses
    that by rounding), and ``with_abs`` adds the absolute terms.
    """
    n = pos.shape[0]
    g = xb.shape[1]
    n_chunks = part.shape[1]
    rows = -(-n // n_chunks)
    for k in numba.prange(n_chunks):
        lag = np.zeros(g)  # stays 0 for Geary, so q does too
        laga = np.empty(g)
        own = np.empty(g)
        acc = np.zeros((N_SUMS, g))
        for i in range(k * rows, min(n, (k + 1) * rows)):
            for c in range(g):
                own[c] = np.float64(xb[pos[i], c]) - xm[c]
            if geary:
                _row_geary(ptr, ind, dat, yb, ym, pos, i, own, acc[GEARY])
            else:
                _row_lag(ptr, ind, dat, diag[i], yb, ym, pos, i, lag)
            if with_abs:
                _row_lag_abs(ptr, ind, dat, diag[i], yb, ym, pos, i, laga)
            di = degree[i]
            for c in range(g):
                xa = own[c]
                acc[Q, c] += xa * lag[c]
                acc[L1, c] += xa * di
                acc[L2, c] += xa * xa * di
                if with_abs:
                    acc[Q_ABS, c] += abs(xa) * laga[c]
                    acc[L1_ABS, c] += abs(xa) * di
        part[0, k] = acc


@njit
def sum_chunks(part: NDArray[np.float64], out: NDArray[np.float64]) -> None:
    """Sum chunk partials in order: ``out[p, c, t] = sum_k part[p, k, t, c]``."""
    n_rows, n_chunks, n_sums, g = part.shape
    for p in numba.prange(n_rows):
        for c in range(g):
            for t in range(n_sums):
                s = 0.0
                for k in range(n_chunks):
                    s += part[p, k, t, c]
                out[p, c, t] = s


@njit
def block_from_csc(
    cptr: NDArray[np.integer], cind: NDArray[np.integer], cval: NDArray[np.floating], cols: NDArray[np.int64], out: NDArray[np.floating]
) -> None:
    """Copy CSC columns ``cols`` into a dense C-ordered block (raw values, zeros elsewhere).

    Each task owns FILL_ROWS rows: it zeroes them, then writes each column’s entries in them (found by binary search).
    """
    n, width = out.shape
    for b in numba.prange((n + FILL_ROWS - 1) // FILL_ROWS):
        lo, hi = b * FILL_ROWS, min(n, (b + 1) * FILL_ROWS)
        out[lo:hi] = 0
        for k in range(width):
            f = cols[k]
            first = cptr[f] + np.searchsorted(cind[cptr[f] : cptr[f + 1]], lo)
            for t in range(first, cptr[f + 1]):
                i = cind[t]
                if i >= hi:
                    break
                out[i, k] = cval[t]


@njit
def block_from_dense(x: NDArray[np.floating], cols: NDArray[np.int64], out: NDArray[np.floating]) -> None:
    """Copy columns ``cols`` of x into a C-ordered block (rows in parallel)."""
    for i in numba.prange(x.shape[0]):
        for k in range(cols.shape[0]):
            out[i, k] = x[i, cols[k]]
