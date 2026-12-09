# SPDX-License-Identifier: MPL-2.0
"""Moran’s I and Geary’s C: input handling, the dense / sparse split and the null loop."""

from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING, cast

import numba
import numpy as np
from scipy import sparse

from .. import types
from .._validation import validate_bytes
from ..stats._moments import csc_moments, dense_moments
from ._graph import KERNEL_FLOATS, prepare_graph
from ._kernels import GEARY, L2, N_SUMS, Q, block_from_csc, block_from_dense, dense_observed, dense_permuted, inverse, sparse_sums, sum_chunks
from ._moments import analytic_moments
from ._permutations import PERM_BATCH, NullSums, perm_batches
from ._types import Autocorr


if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from ..stats._moments import Moments
    from ..typing import CpuArray, GraphLike, RNGLike, SeedLike, ValuesLike
    from ._graph import Graph
    from ._types import PermStats

    type Values = sparse.csc_matrix | NDArray[np.floating]


__all__ = ["autocorr_"]


DENSE_MIN = 0.10
"""Features with at least this share of non-zero cells take the dense kernels."""
BLOCK_BYTES = 384 << 20
"""Dense blocks hold at most this many bytes of values per array (cells × columns, input dtype)..."""
BLOCK_MAX = 256
"""... and at most this many columns."""
ROW_CHUNK = 8192
"""At most this many graph rows per dense task..."""
ROW_CHUNK_MIN = 1024
"""... and at least this many."""
DENSE_TASKS = 256
"""Rows per dense task are chosen from the cell count (never the threads or the batch) to give about this many tasks."""
TASKS_PER_THREAD = 32
"""Sparse tasks per thread (balances features of very different sizes)."""
MATRIX_NDIM = 2
MAX_CELLS = 2**31
"""Graph positions are int32 (and bounded draws 32-bit), so graphs hold at most this many cells."""


def _computed(x: ValuesLike) -> CpuArray:
    """Compute a dask array (its chunks are numpy or scipy sparse), so its shape is known."""
    return cast("CpuArray", x.compute()) if isinstance(x, types.DaskArray) else x


def _check_format(a: GraphLike | CpuArray) -> None:
    """Reject sparse formats other than CSR and CSC (the kernels read compressed rows or columns)."""
    if sparse.issparse(a) and not isinstance(a, types.CSBase):
        msg = f"sparse inputs must be CSR or CSC, got {type(a).__name__}"
        raise TypeError(msg)


def _check(graph: GraphLike, n_perms: int, *arrays: CpuArray) -> int:
    """Check formats and shapes before any work; return ``n_perms`` as an int."""
    n_perms = operator.index(n_perms)  # rejects floats, even integral ones
    if n_perms < 0:
        msg = f"n_perms must be non-negative, got {n_perms}"
        raise ValueError(msg)
    _check_format(graph)
    if len(graph.shape) != MATRIX_NDIM or graph.shape[0] != graph.shape[1]:
        msg = f"graph must be square (cells × cells), got shape {graph.shape}"
        raise ValueError(msg)
    n = graph.shape[0]
    if not 0 < n <= MAX_CELLS:
        msg = f"graph must have at least one cell and at most {MAX_CELLS}, got {n}"
        raise ValueError(msg)
    for a in arrays:
        _check_format(a)
        if len(a.shape) != MATRIX_NDIM or a.shape[0] != n:
            msg = f"values must be 2-D (cells × features) with {n} rows, got shape {a.shape}"
            raise ValueError(msg)
    return n_perms


def _features(x: CpuArray) -> tuple[Values, Moments]:
    """Convert values for the kernels and compute their per-feature moments.

    Sparse input becomes a canonical CSC matrix, dense input a C-ordered array, each in its own float dtype
    (float32 is read as float64 inside the kernels, which is exact). The caller’s arrays are never modified.
    """
    if isinstance(x, types.CSBase):
        xs = sparse.csc_matrix(x, copy=True)
        if xs.dtype not in KERNEL_FLOATS:
            xs = sparse.csc_matrix(xs.astype(np.float64))
        xs.sum_duplicates()  # also sorts the indices
        xs.eliminate_zeros()
        return xs, csc_moments(xs)
    xd = cast("NDArray[np.floating]", np.ascontiguousarray(x, dtype=x.dtype if x.dtype in KERNEL_FLOATS else np.float64))
    return xd, dense_moments(xd)


def _row_chunk(n_cells: int, n_rows: int) -> int:
    """Return the graph rows per dense task: about DENSE_TASKS tasks per call, within [ROW_CHUNK_MIN, ROW_CHUNK].

    It depends only on the cell count and the call’s permutation rows, never on the thread count.
    """
    return int(min(ROW_CHUNK, max(ROW_CHUNK_MIN, -(-n_cells * n_rows // DENSE_TASKS))))


def _block_width(n_cells: int, itemsize: int, block_bytes: int) -> int:
    """Return the most columns a dense block holds: at least 1, at most BLOCK_MAX and, if more than 1, within block_bytes."""
    return max(1, min(BLOCK_MAX, block_bytes // (itemsize * n_cells)))


def _blocks(n_cells: int, n_cols: int, itemsize: int, block_bytes: int) -> list[slice]:
    """Split columns into equal blocks, as few as :func:`_block_width` allows (each block is one graph pass)."""
    width = _block_width(n_cells, itemsize, block_bytes)
    n_blocks = max(1, -(-n_cols // width))
    edges = np.linspace(0, n_cols, n_blocks + 1).round().astype(np.int64)
    return [slice(a, b) for a, b in itertools.pairwise(edges) if b > a]


def _budget(working_memory: int | None, n_cells: int, itemsize: int) -> tuple[int, int]:
    """Return the bytes per dense block and the permutations per batch for a ``working_memory`` budget in bytes.

    Without a budget: BLOCK_BYTES and PERM_BATCH. With one, the dense block takes half of it (at most BLOCK_BYTES),
    and each permutation in a batch takes its row and inverse (int32 per cell) and the dense partial sums of the widest block.
    """
    if working_memory is None:
        return BLOCK_BYTES, PERM_BATCH
    block_bytes = min(BLOCK_BYTES, working_memory // 2)
    n_chunks = -(-n_cells // _row_chunk(n_cells, PERM_BATCH))
    partials = n_chunks * N_SUMS * np.dtype(np.float64).itemsize * _block_width(n_cells, itemsize, block_bytes)
    per_perm = 2 * np.dtype(np.int32).itemsize * n_cells + partials
    return block_bytes, max(1, min(PERM_BATCH, (working_memory - block_bytes) // per_perm))


def _feature_chunk(n_rows: int, n_feats: int) -> int:
    """Return the features per sparse task: about TASKS_PER_THREAD tasks per thread over all permutation rows."""
    tasks = max(1, -(-TASKS_PER_THREAD * numba.get_num_threads() // n_rows))
    return max(1, -(-n_feats // tasks))


def _dense_sums(
    graph: Graph,
    xb: NDArray[np.floating],
    mean: NDArray[np.float64],
    inv: NDArray[np.int32],
    *,
    geary: bool,
    first_observed: bool,
    with_abs: bool,
) -> NDArray[np.float64]:
    """Return the (rows, columns, N_SUMS) sums of one block of columns, over the pair graph (each unordered pair once).

    Row 0 goes to :func:`dense_observed` when it is the observed arrangement, the rest to :func:`dense_permuted`.
    """
    g, diag = graph.pairs, graph.diag
    n_rows, n = inv.shape
    out = np.empty((n_rows, xb.shape[1], N_SUMS))

    first = 0
    if first_observed:
        part = np.empty((1, -(-n // _row_chunk(n, 1)), N_SUMS, xb.shape[1]))
        dense_observed(g.indptr, g.indices, g.data, diag, graph.degree, xb, mean, geary, with_abs, inv[0], part)
        sum_chunks(part, out[:1])
        first = 1
    if n_rows > first:
        rest = inv[first:]
        # chunked as for a full batch, so a permutation’s sums don’t depend on its batch
        part = np.empty((n_rows - first, -(-n // _row_chunk(n, PERM_BATCH)), N_SUMS, xb.shape[1]))
        dense_permuted(g.indptr, g.indices, g.data, diag, graph.degree, xb, mean, rest, part)
        sum_chunks(part, out[first:])
    return out


def _sparse_part(graph: Graph, x: Values, features: NDArray[np.int64], perms: NDArray[np.int32], out: NDArray[np.float64], *, with_abs: bool) -> None:
    """Sum the sparse features into ``out[:, features]`` (uncentred: centring would fill their zeros)."""
    chunk = _feature_chunk(perms.shape[0], len(features))
    if sparse.issparse(x):
        xs, feats, target = x, features, out
    else:  # dense input: only its sparse columns, as CSC
        xs, feats = sparse.csc_matrix(x[:, features]), np.arange(len(features))
        target = np.empty((perms.shape[0], len(features), N_SUMS))
    pg = graph.pairs
    sparse_sums(pg.indptr, pg.indices, pg.data, graph.diag, graph.degree, xs.indptr, xs.indices, xs.data, feats, perms, chunk, with_abs, target)
    if target is not out:
        out[:, features] = target


def _dense_part(
    graph: Graph,
    x: Values,
    features: NDArray[np.int64],
    *,
    mean: NDArray[np.float64],
    perms: NDArray[np.int32],
    out: NDArray[np.float64],
    geary: bool,
    first_observed: bool,
    with_abs: bool,
    block_bytes: int,
) -> None:
    """Sum the dense features into ``out[:, features]``, in centred column blocks (no cancellation)."""
    n = x.shape[0]
    inv = np.empty_like(perms)
    inverse(perms, inv)
    for block in _blocks(n, len(features), x.dtype.itemsize, block_bytes):
        cols = features[block]
        xb = np.empty((n, len(cols)), x.dtype)  # raw values in the input dtype, centred inside the kernel
        if sparse.issparse(x):
            block_from_csc(x.indptr, x.indices, x.data, cols, xb)
        else:
            block_from_dense(x, cols, xb)
        m = np.ascontiguousarray(mean[cols])
        sums = _dense_sums(graph, xb, m, inv, geary=geary, first_observed=first_observed, with_abs=with_abs)
        out[:, cols] = sums
        if geary:  # its numerator l2 - 2q, except the observed row, which keeps its direct sum (exact zeros)
            permuted = slice(1, None) if first_observed else slice(None)
            out[permuted, cols, GEARY] = sums[permuted, :, L2] - 2.0 * sums[permuted, :, Q]


def _univariate_sums(
    graph: Graph, x: Values, moments: Moments, perms: NDArray[np.int32], *, geary: bool, first_observed: bool, with_abs: bool, block_bytes: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the sums per permutation row and feature, and the mean each feature’s sums are taken around (0 for dense blocks)."""
    density = moments.nnz / max(x.shape[0], 1)
    sparse_feats = np.flatnonzero(density < DENSE_MIN).astype(np.int64)
    dense_feats = np.flatnonzero(density >= DENSE_MIN).astype(np.int64)
    out = np.empty((perms.shape[0], x.shape[1], N_SUMS))
    centre = moments.mean.copy()
    if len(sparse_feats):
        _sparse_part(graph, x, sparse_feats, perms, out, with_abs=with_abs)
    if len(dense_feats):
        _dense_part(
            graph,
            x,
            dense_feats,
            mean=moments.mean,
            perms=perms,
            out=out,
            geary=geary,
            first_observed=first_observed,
            with_abs=with_abs,
            block_bytes=block_bytes,
        )
        centre[dense_feats] = 0.0
    return out, centre


def _statistic(
    graph: Graph, x: Values, moments: Moments, perms: NDArray[np.int32], *, geary: bool, observed: bool, with_abs: bool, block_bytes: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Moran’s I, or with ``geary`` Geary’s C, and its tie scale per permutation row and feature."""
    s, xb = _univariate_sums(graph, x, moments, perms, geary=geary, first_observed=observed, with_abs=with_abs, block_bytes=block_bytes)
    q, qa, l1, la, l2, gnum = (s[..., k] for k in range(N_SUMS))
    n, w, m2 = graph.degree.shape[0], graph.s0, moments.m2
    with np.errstate(divide="ignore", invalid="ignore"):
        if geary:
            stat = (n - 1) * gnum / (2 * w * m2)
            scale = (n - 1) * (l2 + 2 * qa) / (2 * w * m2)
        else:
            stat = n / w * (q - xb * l1 + xb**2 * w) / m2
            scale = n / w * (qa + np.abs(xb) * la + xb**2 * w) / m2
    stat[:, moments.constant] = np.nan
    return stat, scale


def autocorr_(
    graph: GraphLike,
    x: ValuesLike,
    *,
    geary: bool,
    n_perms: int,
    rng: RNGLike | SeedLike | None,
    working_memory: int | None,
    progress: Callable[[int], object] | None,
) -> Autocorr[PermStats | None]:
    """Compute Moran’s I, or with ``geary`` Geary’s C (see :func:`fast_array_utils.graph.morans_i`)."""
    xc = _computed(x)
    n_perms = _check(graph, n_perms, xc)
    budget = None if working_memory is None else validate_bytes(working_memory)
    permuting = n_perms > 0
    g = prepare_graph(graph, permute=permuting)
    values, moments = _features(xc)
    block_bytes, batch = _budget(budget, values.shape[0], values.dtype.itemsize)

    # phase 1: the observed statistic and its analytic moments
    observed = _statistic(g, values, moments, g.position[None], geary=geary, observed=True, with_abs=permuting, block_bytes=block_bytes)
    stat, scale = (a[0] for a in observed)
    expected, var = analytic_moments(g, moments.m2, moments.m4, geary=geary)
    var = np.where(moments.constant, np.nan, var)
    if not permuting:
        return Autocorr(stat, expected, var, None)

    # phase 2: the permutation null, reduced batch by batch
    null = NullSums(stat, scale, progress)
    for perms in perm_batches(n_perms, rng, g.position, batch):
        null.add(_statistic(g, values, moments, perms, geary=geary, observed=False, with_abs=False, block_bytes=block_bytes)[0])
    return Autocorr(stat, expected, var, null.stats())

