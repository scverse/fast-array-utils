# SPDX-License-Identifier: MPL-2.0
"""The weights graph as the kernels read it: cell positions, permutation-invariant sums and the pair graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numba
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ..numba import njit
from ._transpose import csr_to_csc, is_canonical


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._types import GraphLike


__all__ = ["KERNEL_FLOATS", "Graph", "diagonal", "graph_rows", "prepare_graph"]


KERNEL_FLOATS = (np.float32, np.float64)
"""Value and weight dtypes the kernels read as they are; anything else is converted to float64."""
LOCAL_SPAN = 1024
"""Median ``|i - j|`` over the graph’s edges up to which the cells’ own order counts as local (no relabelling)."""
LOCAL_SAMPLE = 100_000
"""Edges sampled for that median."""
NO_INDEX = np.iinfo(np.int64).max
"""Sentinel for an exhausted row in the merge of W’s and Wᵀ’s rows."""


@dataclass(frozen=True)
class Graph:
    """The weights by graph position, and their permutation-invariant sums."""

    w: sparse.csr_matrix
    """W by graph position (canonical CSR, float32 or float64)."""
    position: NDArray[np.int32]
    """Cell c sits at graph position ``position[c]``."""
    degree: NDArray[np.float64]
    """Row sums + column sums by position (zeros if the sums weren’t computed)."""
    s0: np.float64
    r"""Sum of the weights."""
    s1: np.float64
    r""":math:`\frac12 \sum_{ij} (w_{ij} + w_{ji})^2`."""
    s2: np.float64
    r""":math:`\sum_i \text{degree}_i^2`."""
    pairs: sparse.csr_matrix | None
    """Pair graph S: row i lists j > i with :math:`s_{ij} = w_{ij} + w_{ji}` (``None`` if the sums weren’t computed)."""
    diag: NDArray[np.float64]
    """:math:`w_{ii}` by position (zeros if the sums weren’t computed)."""


@njit
def graph_rows(  # noqa: PLR0917 (numba: flat positional arguments only)
    ptr: NDArray[np.integer],
    ind: NDArray[np.integer],
    dat: NDArray[np.floating],
    tptr: NDArray[np.integer],
    tind: NDArray[np.integer],
    tdat: NDArray[np.floating],
    rows: NDArray[np.float64],
) -> None:
    r"""Compute per-row sums of W from the sorted CSR arrays of W and of Wᵀ.

    ``rows[0, i]`` is the row sum, ``rows[1, i]`` the column sum, ``rows[2, i]`` :math:`\sum_j w_{ij}^2`,
    and ``rows[3, i]`` :math:`\sum_j w_{ij} w_{ji}` (a merge of row i of W and of Wᵀ).
    """
    for i in numba.prange(ptr.shape[0] - 1):
        total = square = 0.0
        for e in range(ptr[i], ptr[i + 1]):
            w = np.float64(dat[e])  # float32 weights: square in float64
            total += w
            square += w * w

        column = 0.0
        for e in range(tptr[i], tptr[i + 1]):
            column += tdat[e]

        cross = 0.0
        a, b = ptr[i], tptr[i]
        while a < ptr[i + 1] and b < tptr[i + 1]:
            if ind[a] == tind[b]:
                cross += np.float64(dat[a]) * tdat[b]
                a += 1
                b += 1
            elif ind[a] < tind[b]:
                a += 1
            else:
                b += 1

        rows[0, i] = total
        rows[1, i] = column
        rows[2, i] = square
        rows[3, i] = cross


@njit
def _pair_graph_counts(
    ptr: NDArray[np.integer], ind: NDArray[np.integer], tptr: NDArray[np.integer], tind: NDArray[np.integer], counts: NDArray[np.int64]
) -> None:
    """Set ``counts[i]`` to the number of j > i with a weight in either direction (merge of row i of W and of Wᵀ)."""
    for i in numba.prange(ptr.shape[0] - 1):
        a, b, c = ptr[i], tptr[i], 0
        while a < ptr[i + 1] or b < tptr[i + 1]:
            ja = ind[a] if a < ptr[i + 1] else NO_INDEX
            jb = tind[b] if b < tptr[i + 1] else NO_INDEX
            j = min(ja, jb)
            a += ja == j
            b += jb == j
            c += j > i
        counts[i] = c


@njit
def _pair_graph_fill(  # noqa: PLR0917 (numba: flat positional arguments only)
    ptr: NDArray[np.integer],
    ind: NDArray[np.integer],
    dat: NDArray[np.floating],
    tptr: NDArray[np.integer],
    tind: NDArray[np.integer],
    tdat: NDArray[np.floating],
    sptr: NDArray[np.integer],
    sind: NDArray[np.integer],
    sdat: NDArray[np.float64],
    diag: NDArray[np.float64],
) -> None:
    r"""Fill the pair graph S and W’s diagonal.

    Row i of S lists j > i with :math:`s_{ij} = w_{ij} + w_{ji}`, so each unordered pair is visited once:
    :math:`\sum_{ij} w_{ij} x_i x_j = \sum_i (w_{ii} x_i^2 + x_i \sum_{j > i} s_{ij} x_j)`.
    """
    for i in numba.prange(ptr.shape[0] - 1):
        a, b, o = ptr[i], tptr[i], sptr[i]
        d = 0.0
        while a < ptr[i + 1] or b < tptr[i + 1]:
            ja = ind[a] if a < ptr[i + 1] else NO_INDEX
            jb = tind[b] if b < tptr[i + 1] else NO_INDEX
            j = min(ja, jb)
            w = 0.0
            if ja == j:
                w += dat[a]
                a += 1
            if jb == j:
                w += tdat[b]
                b += 1
            if j == i:
                d = dat[a - 1] if ja == j else 0.0  # W’s own diagonal entry (Wᵀ’s is the same one)
            elif j > i:
                sind[o] = j
                sdat[o] = w
                o += 1
        diag[i] = d


@njit
def diagonal(ptr: NDArray[np.integer], ind: NDArray[np.integer], dat: NDArray[np.floating], out: NDArray[np.float64]) -> None:
    """Set ``out[i]`` to :math:`w_{ii}`."""
    for i in numba.prange(ptr.shape[0] - 1):
        d = 0.0
        for e in range(ptr[i], ptr[i + 1]):
            if ind[e] == i:
                d += dat[e]
        out[i] = d


def _is_local(g: sparse.csr_matrix) -> bool:
    """Tell whether the cells’ own order already keeps graph neighbours close (median edge span ≤ LOCAL_SPAN)."""
    if g.nnz == 0:
        return True
    step = max(1, g.nnz // LOCAL_SAMPLE)
    rows = np.searchsorted(g.indptr, np.arange(0, g.nnz, step), side="right") - 1
    return bool(np.median(np.abs(g.indices[::step].astype(np.int64) - rows)) <= LOCAL_SPAN)


def _canonical_csr(graph: GraphLike) -> sparse.csr_matrix:
    """Return the graph as canonical CSR in a kernel dtype, copying only when needed (never modifies the caller’s arrays)."""
    if not sparse.issparse(graph):  # scipy.sparse rejects float16 and non-native byte orders
        graph = np.asarray(graph, dtype=np.float32 if graph.dtype == np.float32 else np.float64)
    g: sparse.csr_matrix = sparse.csr_matrix(graph)  # float32 weights stay float32: the kernels read them exactly
    if g.dtype not in KERNEL_FLOATS:
        g = sparse.csr_matrix(g.astype(np.float64))
    if not is_canonical(g):
        g = g.copy()
        g.sum_duplicates()  # also sorts
    return g


def _relabel(g: sparse.csr_matrix) -> tuple[sparse.csr_matrix, NDArray[np.int32]]:
    """Relabel the cells by reverse Cuthill-McKee, so a permuted cell’s neighbours land close in memory."""
    order = reverse_cuthill_mckee(sparse.csr_matrix(g + g.T), symmetric_mode=True).astype(np.int64)
    position = np.empty(g.shape[0], np.int32)
    position[order] = np.arange(g.shape[0])
    gs = sparse.csr_matrix(g[order][:, order])
    gs.sort_indices()
    return gs, position


def _pair_graph(gs: sparse.csr_matrix, gt: sparse.csc_matrix) -> tuple[sparse.csr_matrix, NDArray[np.float64]]:
    """Build the pair graph S and W’s diagonal from W (CSR) and Wᵀ (W as CSC = Wᵀ as CSR)."""
    n = gs.shape[0]
    counts = np.empty(n, np.int64)
    _pair_graph_counts(gs.indptr, gs.indices, gt.indptr, gt.indices, counts)
    sptr = np.zeros(n + 1, gt.indptr.dtype)
    np.cumsum(counts, out=sptr[1:])
    sind, sdat, diag = np.empty(sptr[-1], gt.indices.dtype), np.empty(sptr[-1]), np.empty(n)
    _pair_graph_fill(gs.indptr, gs.indices, gs.data, gt.indptr, gt.indices, gt.data, sptr, sind, sdat, diag)
    return sparse.csr_matrix((sdat, sind, sptr), shape=(n, n)), diag


def prepare_graph(graph: GraphLike, *, permute: bool, sums: bool = True) -> Graph:
    """Prepare the graph for the kernels.

    With permutations and cells in no local order, the cells are relabelled by reverse Cuthill-McKee;
    for the observed values alone, or cells already stored in a local order, it doesn’t repay its cost.
    Wᵀ gives the column sums, the cross terms of S1, and the pair graph.
    ``sums=False`` (the bivariate sum) skips all of that.
    """
    g = _canonical_csr(graph)
    n = g.shape[0]
    gs, position = _relabel(g) if permute and not _is_local(g) else (g, np.arange(n, dtype=np.int32))
    if not sums:
        zero = np.float64(0)
        return Graph(gs, position, np.zeros(n), zero, zero, zero, None, np.zeros(n))

    gt = csr_to_csc(gs)
    rows = np.empty((4, n))
    graph_rows(gs.indptr, gs.indices, gs.data, gt.indptr, gt.indices, gt.data, rows)
    degree = rows[0] + rows[1]
    pairs, diag = _pair_graph(gs, gt)
    # numpy scalars: an empty graph gives inf/nan downstream, not ZeroDivisionError
    return Graph(gs, position, degree, rows[0].sum(), rows[2].sum() + rows[3].sum(), (degree * degree).sum(), pairs, diag)
