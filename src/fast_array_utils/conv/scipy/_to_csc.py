# SPDX-License-Identifier: MPL-2.0
"""Parallel CSR → CSC conversion: row blocks count and scatter their entries, so each column lists its rows in order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np

from ...numba import njit


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ... import types


__all__ = ["csr_to_csc"]


TRANSPOSE_ROWS = 16384
"""Rows per block."""
TRANSPOSE_COUNTS = 1 << 22
"""Cap on (row blocks × columns) of the count table, so a matrix with many columns doesn’t need a huge one."""
INT32_LIMIT = 2**31
"""Index arrays switch from int32 to int64 at this size, as in scipy."""


@njit
def _count_columns(ptr: NDArray[np.integer], ind: NDArray[np.integer], counts: NDArray[np.int64]) -> None:
    """Count the entries of column j in row block b into ``counts[b, j]`` (equal row blocks)."""
    n = ptr.shape[0] - 1
    rows = -(-n // counts.shape[0])
    for b in numba.prange(counts.shape[0]):
        for i in range(b * rows, min(n, (b + 1) * rows)):
            for e in range(ptr[i], ptr[i + 1]):
                counts[b, ind[e]] += 1


@njit
def _block_starts(counts: NDArray[np.int64], cptr: NDArray[np.int64], start: NDArray[np.int64]) -> None:
    """Fill the column pointers ``cptr`` and each row block’s first slot per column, ``start[b, j]``."""
    n_blocks, n_cols = counts.shape
    for j in numba.prange(n_cols):
        total = 0
        for b in range(n_blocks):
            start[b, j] = total
            total += counts[b, j]
        cptr[j + 1] = total
    for j in range(n_cols):  # prefix sum over the column totals
        cptr[j + 1] += cptr[j]
    for j in numba.prange(n_cols):
        for b in range(n_blocks):
            start[b, j] += cptr[j]


@njit
def _scatter(  # noqa: PLR0917 (numba: flat positional arguments only)
    ptr: NDArray[np.integer],
    ind: NDArray[np.integer],
    dat: NDArray[np.number],
    start: NDArray[np.int64],
    cind: NDArray[np.integer],
    cval: NDArray[np.number],
) -> None:
    """Scatter each row block’s entries to its own slots, so every column lists its rows in increasing order."""
    n = ptr.shape[0] - 1
    rows = -(-n // start.shape[0])
    for b in numba.prange(start.shape[0]):
        nxt = start[b].copy()
        for i in range(b * rows, min(n, (b + 1) * rows)):
            for e in range(ptr[i], ptr[i + 1]):
                j = ind[e]
                cind[nxt[j]] = i
                cval[nxt[j]] = dat[e]
                nxt[j] += 1


def csr_to_csc(x: types.CSBase) -> tuple[NDArray[np.number], NDArray[np.integer], NDArray[np.integer]]:
    """Return the CSC ``data``, ``indices`` and ``indptr`` of a CSR matrix, equal to those of ``x.tocsc()``.

    The result doesn’t depend on the number of row blocks, so it is the same for any thread count.
    """
    n, n_cols = x.shape
    n_blocks = max(1, min(-(-n // TRANSPOSE_ROWS), TRANSPOSE_COUNTS // max(n_cols, 1)))
    counts = np.zeros((n_blocks, n_cols), np.int64)
    _count_columns(x.indptr, x.indices, counts)

    cptr = np.zeros(n_cols + 1, np.int64)
    start = np.empty_like(counts)
    _block_starts(counts, cptr, start)

    # scipy’s index dtype: the inputs’ common one, int64 if the entries or rows don’t fit int32
    idx = np.promote_types(x.indptr.dtype, x.indices.dtype)
    if max(n, x.nnz) >= INT32_LIMIT:
        idx = np.promote_types(idx, np.int64)
    cind = np.empty(x.nnz, idx)
    cval = np.empty(x.nnz, x.data.dtype)
    _scatter(x.indptr, x.indices, x.data, start, cind, cval)
    return cval, cind, cptr.astype(idx)
