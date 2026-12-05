# SPDX-License-Identifier: MPL-2.0
"""Exact randomization moments of the bivariate sum (quadratic assignment statistic)."""

from __future__ import annotations

import math
from functools import cache
from typing import TYPE_CHECKING

import numba
import numpy as np

from ..numba import njit
from ._graph import diagonal, graph_rows
from ._transpose import csr_to_csc


if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy import sparse

    type Block = tuple[int, ...]
    type Partition = tuple[Block, ...]


__all__ = ["cross_moments"]


INDICES = (0, 1, 2, 3)
"""The indices (i, j, k, l) of the product w_ij w_kl in the second moment; 0 and 2 carry x, 1 and 3 carry y."""
POWER_ORDER = 3
"""Power sums of x^a y^b for a, b < POWER_ORDER."""


@njit
def _power_sums(x: NDArray[np.floating], y: NDArray[np.floating], out: NDArray[np.float64]) -> None:
    """Set ``out[k, a, b]`` to the sum over cells of ``x[:, k]**a * y[:, k]**b`` for a, b in 0..2 (row order)."""
    n, n_cols = x.shape
    for k in numba.prange(n_cols):
        s = np.zeros((POWER_ORDER, POWER_ORDER))
        for c in range(n):
            a, b = np.float64(x[c, k]), np.float64(y[c, k])  # float32 input: powers in float64
            s[1, 0] += a
            s[0, 1] += b
            s[1, 1] += a * b
            s[2, 0] += a * a
            s[0, 2] += b * b
            s[2, 1] += a * a * b
            s[1, 2] += a * b * b
            s[2, 2] += a * a * b * b
        s[0, 0] = n
        out[k] = s


def _partitions(items: tuple[int, ...]) -> list[Partition]:
    """Return every set partition of items (15 for four)."""
    if not items:
        return [()]
    head, rest = items[0], items[1:]
    out: list[Partition] = []
    for part in _partitions(rest):
        out.append(((head,), *part))
        out.extend((*part[:b], (head, *part[b]), *part[b + 1 :]) for b in range(len(part)))
    return out


def _key(part: Partition) -> Partition:
    """Return the blocks of indices forced equal (the non-singleton blocks), sorted."""
    return tuple(sorted(tuple(sorted(b)) for b in part if len(b) > 1))


def _coarser(fine: Partition, coarse: Partition) -> list[int] | None:
    """For ``coarse`` coarser than ``fine``, return how many of fine’s blocks each of coarse’s blocks holds; else None."""
    sizes = []
    for cb in coarse:
        inside = [fb for fb in fine if set(fb) <= set(cb)]
        if sum(len(fb) for fb in inside) != len(cb):
            return None
        sizes.append(len(inside))
    return sizes


@cache
def _mobius() -> list[tuple[int, list[tuple[float, Partition]]]]:
    """Möbius inversion on the partition lattice of four indices.

    For each partition p: its block count and the (coefficient, partition q ≥ p) pairs that turn “at least”
    sums (indices in a block equal, others free) into exact-pattern sums (indices equal exactly as in p).
    """
    parts = _partitions(INDICES)
    table = []
    for p in parts:
        terms = []
        for q in parts:
            sizes = _coarser(p, q)
            if sizes is not None:
                terms.append((float(np.prod([(-1) ** (m - 1) * math.factorial(m - 1) for m in sizes])), q))
        table.append((len(p), terms))
    return table


def _graph_sums(gs: sparse.csr_matrix) -> tuple[dict[Partition, float], float, float]:
    """Return the “at least” sums of w_ij w_kl keyed by the forced-equal index blocks, the weight sum and the trace."""
    n = gs.shape[0]
    gt = csr_to_csc(gs)
    rows, diag = np.empty((4, n)), np.empty(n)
    graph_rows(gs.indptr, gs.indices, gs.data, gt.indptr, gt.indices, gt.data, rows)
    diagonal(gs.indptr, gs.indices, gs.data, diag)
    r, c, w2, wwt = rows
    s0, tr = float(r.sum()), float(diag.sum())
    rc, dr, dc = float((r * c).sum()), float((diag * r).sum()), float((diag * c).sum())
    sums = {
        (): s0 * s0,
        ((0, 1),): tr * s0,
        ((2, 3),): tr * s0,
        ((0, 2),): float((r * r).sum()),
        ((1, 3),): float((c * c).sum()),
        ((0, 3),): rc,
        ((1, 2),): rc,
        ((0, 1), (2, 3)): tr * tr,
        ((0, 2), (1, 3)): float(w2.sum()),
        ((0, 3), (1, 2)): float(wwt.sum()),
        ((0, 1, 2),): dr,
        ((0, 2, 3),): dr,
        ((0, 1, 3),): dc,
        ((1, 2, 3),): dc,
        ((0, 1, 2, 3),): float((diag * diag).sum()),
    }
    return sums, s0, tr


def cross_moments(gs: sparse.csr_matrix, x: NDArray[np.floating], y: NDArray[np.floating]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Return the exact mean and variance of :math:`S = \sum_{ij} w_{ij} x_{\pi(i)} y_{\pi(j)}` over all permutations π, per column.

    The moments of a quadratic assignment statistic (Mantel 1967; Hubert 1987) with x and y moved together
    (the bivariate Moran / Lee form of Wartenberg 1985 and Lee 2001), including W’s diagonal and asymmetry.
    :math:`E[S^2]` sums, over the 15 coincidence patterns of the indices (i, j, k, l) of :math:`w_{ij} w_{kl}`,
    the graph’s exact-pattern sum times the values’ exact-pattern sum, divided by the falling factorial
    :math:`n (n - 1) \cdots`. “At least” sums (O(nnz) graph sums, power sums of x and y) become exact-pattern sums
    by Möbius inversion. Values far from zero mean relative to their spread lose precision.
    """
    n = gs.shape[0]
    graph, s0, tr = _graph_sums(gs)
    ps = np.empty((x.shape[1], POWER_ORDER, POWER_ORDER))
    _power_sums(x, y, ps)

    def at_least_values(part: Partition) -> NDArray[np.float64]:
        out = np.ones(x.shape[1])
        for b in part:
            out *= ps[:, sum(i % 2 == 0 for i in b), sum(i % 2 == 1 for i in b)]
        return out

    second = np.zeros(x.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        for n_blocks, terms in _mobius():
            if n_blocks > n:  # needs more distinct cells than the graph has
                continue
            exact_graph, exact_values = 0.0, np.zeros(x.shape[1])
            for mu, q in terms:
                exact_graph += mu * graph[_key(q)]
                exact_values += mu * at_least_values(q)
            falling = np.prod([np.float64(n - t) for t in range(n_blocks)])
            second += exact_graph * exact_values / falling
        off_diagonal = (s0 - tr) * (ps[:, 1, 0] * ps[:, 0, 1] - ps[:, 1, 1]) / (np.float64(n) * (n - 1)) if n > 1 else 0.0
        mean = off_diagonal + tr * ps[:, 1, 1] / n
    return mean, second - mean * mean
