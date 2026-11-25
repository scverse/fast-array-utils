# SPDX-License-Identifier: MPL-2.0
"""Parallel, deterministic CSR → CSC transposition and a parallel canonical-format check."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np
from scipy import sparse

from ..numba import njit


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .. import types


__all__ = ["csr_to_csc", "is_canonical"]


TRANSPOSE_ROWS = 16384
"""Rows per block of the transposition."""
TRANSPOSE_COUNTS = 1 << 22
"""Cap on (row blocks × columns) of the transposition’s count table, so a square graph doesn’t need a huge one."""
INT32_LIMIT = 2**31
"""Index arrays switch from int32 to int64 at this size."""


@njit
def _count_columns(ptr: NDArray[np.integer], ind: NDArray[np.integer], dat: NDArray[np.floating], counts: NDArray[np.int64]) -> None:
    """Count the non-zero entries of column j in row block b into ``counts[b, j]`` (equal row blocks)."""
    n = ptr.shape[0] - 1
    rows = -(-n // counts.shape[0])
    for b in numba.prange(counts.shape[0]):
        for i in range(b * rows, min(n, (b + 1) * rows)):
            for e in range(ptr[i], ptr[i + 1]):
                if dat[e] != 0:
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
    dat: NDArray[np.floating],
    start: NDArray[np.int64],
    cind: NDArray[np.integer],
    cval: NDArray[np.floating],
) -> None:
    """Scatter each row block’s non-zeros to its own slots, so every column lists its rows in increasing order."""
    n = ptr.shape[0] - 1
    rows = -(-n // start.shape[0])
    for b in numba.prange(start.shape[0]):
        nxt = start[b].copy()
        for i in range(b * rows, min(n, (b + 1) * rows)):
            for e in range(ptr[i], ptr[i + 1]):
                v = dat[e]
                if v != 0:
                    j = ind[e]
                    cind[nxt[j]] = i
                    cval[nxt[j]] = v
                    nxt[j] += 1


def csr_to_csc(x: types.CSBase) -> sparse.csc_matrix:
    """Return the canonical CSC matrix (sorted, no explicit zeros) of a canonical CSR matrix, in its own dtype.

    The result doesn’t depend on the number of row blocks, so it is the same for any thread count.
    """
    n, n_cols = x.shape
    n_blocks = max(1, min(-(-n // TRANSPOSE_ROWS), TRANSPOSE_COUNTS // max(n_cols, 1)))
    counts = np.zeros((n_blocks, n_cols), np.int64)
    _count_columns(x.indptr, x.indices, x.data, counts)

    cptr = np.zeros(n_cols + 1, np.int64)
    start = np.empty_like(counts)
    _block_starts(counts, cptr, start)

    nnz = int(cptr[-1])
    # one index dtype for both arrays: scipy would upcast a mix
    idx: type[np.int32 | np.int64] = np.int32 if max(n, nnz) < INT32_LIMIT else np.int64
    cind: NDArray[np.int32 | np.int64] = np.empty(nnz, idx)
    cval: NDArray[np.floating] = np.empty(nnz, x.data.dtype)
    cind_ptr: NDArray[np.int32 | np.int64] = cptr.astype(idx)
    _scatter(x.indptr, x.indices, x.data, start, cind, cval)
    out: sparse.csc_matrix = sparse.csc_matrix((cval, cind, cind_ptr), shape=(n, n_cols))
    return out


@njit
def _sorted_rows(ptr: NDArray[np.integer], ind: NDArray[np.integer], ok: NDArray[np.bool_]) -> None:
    """Set ``ok[i]`` if row i’s indices strictly increase (sorted, no duplicates)."""
    for i in numba.prange(ptr.shape[0] - 1):
        good = True
        for e in range(ptr[i] + 1, ptr[i + 1]):
            if ind[e] <= ind[e - 1]:
                good = False
                break
        ok[i] = good


def is_canonical(x: types.CSBase) -> bool:
    """Tell whether a compressed matrix has sorted indices and no duplicates, without touching the caller’s object."""
    ok = np.empty(x.indptr.shape[0] - 1, np.bool_)
    _sorted_rows(x.indptr, x.indices, ok)
    return bool(ok.all())
