# SPDX-License-Identifier: MPL-2.0
"""Per-feature moments (two passes, fixed chunks: byte-identical for any thread count) and the analytic moments of I and C.

These two-pass helpers stay local until :func:`fast_array_utils.stats.mean_var` has a deterministic two-pass version;
then mean and m2 come from it and only the fourth-power pass (for the kurtosis) stays here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numba
import numpy as np

from ..numba import njit


if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy import sparse

    from ._graph import Graph


__all__ = ["Moments", "analytic_moments", "csc_moments", "dense_moments"]


MOMENT_ROWS = 4096
"""Rows per chunk of the column moments of a dense array."""


class Moments(NamedTuple):
    """Per-feature moments of cells × features values."""

    mean: NDArray[np.float64]
    m2: NDArray[np.float64]
    """Centred sum of squares."""
    m4: NDArray[np.float64]
    """Centred sum of fourth powers."""
    constant: NDArray[np.bool_]
    nnz: NDArray[np.int64]


@njit
def _csc_moments(  # noqa: PLR0917 (numba: flat positional arguments only)
    cptr: NDArray[np.integer],
    cval: NDArray[np.floating],
    n: int,
    mean: NDArray[np.float64],
    m2: NDArray[np.float64],
    m4: NDArray[np.float64],
    constant: NDArray[np.bool_],
) -> None:
    """Compute mean, centred sums of squares and fourth powers, and constancy of each column of a CSC matrix with n rows.

    Two passes per column, no cancellation; the zero cells are added once as ``(n - nnz) * mean**k``.
    """
    for f in numba.prange(cptr.shape[0] - 1):
        lo, hi = cptr[f], cptr[f + 1]
        total = 0.0
        for t in range(lo, hi):
            total += cval[t]
        mu = total / n

        d2 = d4 = 0.0
        top, bottom = -np.inf, np.inf
        for t in range(lo, hi):
            d = cval[t] - mu
            d2 += d * d
            d4 += d**4
            top = max(top, cval[t])
            bottom = min(bottom, cval[t])

        zeros = n - (hi - lo)
        mean[f] = mu
        m2[f] = d2 + zeros * mu**2
        m4[f] = d4 + zeros * mu**4
        if zeros:
            top, bottom = max(top, 0.0), min(bottom, 0.0)
        constant[f] = hi == lo or top == bottom


def csc_moments(x: sparse.csc_matrix) -> Moments:
    """Return the per-feature moments of a canonical CSC matrix."""
    n_feats = x.shape[1]
    mean, m2, m4 = np.empty(n_feats), np.empty(n_feats), np.empty(n_feats)
    constant = np.empty(n_feats, np.bool_)
    _csc_moments(x.indptr, x.data, x.shape[0], mean, m2, m4, constant)
    return Moments(mean, m2, m4, constant, np.diff(x.indptr).astype(np.int64))


@njit
def _dense_column_sums(x: NDArray[np.floating], part: NDArray[np.float64]) -> None:
    """Sum each column’s non-zeros per chunk of MOMENT_ROWS rows (read contiguously).

    ``part[k, :, f]`` holds chunk k’s sum, count, maximum and minimum of column f’s non-zeros.
    """
    n, n_feats = x.shape
    for k in numba.prange(part.shape[0]):
        for f in range(n_feats):
            part[k, 2, f] = -np.inf
            part[k, 3, f] = np.inf
        for i in range(k * MOMENT_ROWS, min(n, (k + 1) * MOMENT_ROWS)):
            for f in range(n_feats):
                v = np.float64(x[i, f])
                if v != 0:
                    part[k, 0, f] += v
                    part[k, 1, f] += 1
                    part[k, 2, f] = max(part[k, 2, f], v)
                    part[k, 3, f] = min(part[k, 3, f], v)


@njit
def _dense_column_central(x: NDArray[np.floating], mean: NDArray[np.float64], part: NDArray[np.float64]) -> None:
    """Sum the second and fourth powers of each column’s centred non-zeros per chunk of MOMENT_ROWS rows."""
    n, n_feats = x.shape
    for k in numba.prange(part.shape[0]):
        for i in range(k * MOMENT_ROWS, min(n, (k + 1) * MOMENT_ROWS)):
            for f in range(n_feats):
                v = np.float64(x[i, f])
                if v != 0:
                    d = v - mean[f]
                    part[k, 0, f] += d * d
                    part[k, 1, f] += d**4


def _ordered_sum(part: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sum chunk partials over the first axis, in order."""
    out = np.zeros(part.shape[1:])
    for k in range(part.shape[0]):
        out += part[k]
    return out


def dense_moments(x: NDArray[np.floating]) -> Moments:
    """Return the per-feature moments of a dense C-ordered array.

    Two passes over row chunks, partials summed in order; the zero cells are added once, as in :func:`csc_moments`.
    """
    n, n_feats = x.shape
    n_chunks = max(1, -(-n // MOMENT_ROWS))

    first = np.zeros((n_chunks, 4, n_feats))
    _dense_column_sums(x, first)
    total, count = _ordered_sum(first[:, 0]), _ordered_sum(first[:, 1])
    top, bottom = first[:, 2].max(0), first[:, 3].min(0)
    mean = total / n

    second = np.zeros((n_chunks, 2, n_feats))
    _dense_column_central(x, mean, second)
    zeros = n - count
    m2 = _ordered_sum(second[:, 0]) + zeros * mean**2
    m4 = _ordered_sum(second[:, 1]) + zeros * mean**4

    top = np.where(zeros > 0, np.maximum(top, 0.0), top)
    bottom = np.where(zeros > 0, np.minimum(bottom, 0.0), bottom)
    return Moments(mean, m2, m4, (count == 0) | (top == bottom), count.astype(np.int64))


def analytic_moments(graph: Graph, m2: NDArray[np.float64], m4: NDArray[np.float64], *, geary: bool) -> tuple[float, NDArray[np.float64]]:
    """Return the expectation and the variance under randomization of Moran’s I, or with ``geary`` of Geary’s C.

    The randomization moments of Cliff and Ord (1981), with each feature’s kurtosis b2 (as esda’s ``VI_rand`` and ``VC_rand``).
    They assume :math:`w_{ii} = 0`, so a graph with self-loops gets NaN.
    """
    if graph.diag.any():
        return np.nan, np.full_like(m2, np.nan)
    n = np.float64(graph.degree.shape[0])  # numpy division: n < 4 gives inf/nan, not ZeroDivisionError
    s0, s1, s2 = graph.s0, graph.s1, graph.s2
    with np.errstate(divide="ignore", invalid="ignore"):
        b2 = n * m4 / m2**2
        if geary:
            vc_num = (
                (n - 1) * s1 * (n * n - 3 * n + 3 - (n - 1) * b2)
                - 0.25 * (n - 1) * s2 * (n * n + 3 * n - 6 - (n * n - n + 2) * b2)
                + s0**2 * (n * n - 3 - (n - 1) ** 2 * b2)
            )
            return 1.0, vc_num / (n * (n - 2) * (n - 3) * s0**2)
        ei = -1.0 / (n - 1)
        vi_num = n * ((n * n - 3 * n + 3) * s1 - n * s2 + 3 * s0**2) - b2 * ((n * n - n) * s1 - 2 * n * s2 + 6 * s0**2)
        return float(ei), vi_num / ((n - 1) * (n - 2) * (n - 3) * s0**2) - ei**2
