# SPDX-License-Identifier: MPL-2.0
"""Parallel CSR ↔ CSC conversion.

Blocks along the major axis count and scatter their entries, so each minor-axis slice lists its major indices in order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np
from scipy import sparse

from ...numba import njit


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ... import types


__all__ = ["compressed_transpose"]


BLOCK_SIZE = 16384
"""Major-axis slices (CSR rows, CSC columns) per block."""
MAX_COUNT_ENTRIES = 1 << 22
"""Cap on (blocks × minor-axis length) of the count table, so a matrix with a long minor axis doesn’t need a huge one."""


@njit
def _count_minor(x: types.CSBase, counts: NDArray[np.int64]) -> None:
    """Count the entries of minor index j in major block b into ``counts[b, j]`` (equal blocks)."""
    n = x.indptr.shape[0] - 1
    rows = -(-n // counts.shape[0])
    for b in numba.prange(counts.shape[0]):
        for i in range(b * rows, min(n, (b + 1) * rows)):
            for e in range(x.indptr[i], x.indptr[i + 1]):
                counts[b, x.indices[e]] += 1


@njit
def _block_starts(counts: NDArray[np.int64], cptr: NDArray[np.int64], start: NDArray[np.int64]) -> None:
    """Fill the output pointers ``cptr`` and each block’s first slot per minor index, ``start[b, j]``."""
    n_blocks, n_minor = counts.shape
    for j in numba.prange(n_minor):
        total = 0
        for b in range(n_blocks):
            start[b, j] = total
            total += counts[b, j]
        cptr[j + 1] = total
    for j in range(n_minor):  # prefix sum over the totals
        cptr[j + 1] += cptr[j]
    for j in numba.prange(n_minor):
        for b in range(n_blocks):
            start[b, j] += cptr[j]


@njit
def _scatter(x: types.CSBase, start: NDArray[np.int64], cind: NDArray[np.integer], cval: NDArray[np.number]) -> None:
    """Scatter each block’s entries to its own slots, so every minor index lists its major indices in increasing order."""
    n = x.indptr.shape[0] - 1
    rows = -(-n // start.shape[0])
    for b in numba.prange(start.shape[0]):
        nxt = start[b].copy()
        for i in range(b * rows, min(n, (b + 1) * rows)):
            for e in range(x.indptr[i], x.indptr[i + 1]):
                j = x.indices[e]
                cind[nxt[j]] = i
                cval[nxt[j]] = x.data[e]
                nxt[j] += 1


def compressed_transpose(x: types.CSBase) -> tuple[NDArray[np.number], NDArray[np.integer], NDArray[np.integer]]:
    """Return ``data``, ``indices`` and ``indptr`` of ``x`` in the other compressed format, equal to scipy’s conversion.

    The result doesn’t depend on the number of blocks, so it is the same for any thread count.
    """
    n = x.indptr.shape[0] - 1
    n_minor = x.shape[1] if x.format == "csr" else x.shape[0]
    n_blocks = max(1, min(-(-n // BLOCK_SIZE), MAX_COUNT_ENTRIES // max(n_minor, 1)))
    counts = np.zeros((n_blocks, n_minor), np.int64)
    _count_minor(x, counts)
    cptr = np.zeros(n_minor + 1, np.int64)
    start = np.empty_like(counts)
    _block_starts(counts, cptr, start)

    idx = sparse.get_index_dtype((x.indptr, x.indices), maxval=max(n, x.nnz))  # as scipy’s tocsc/tocsr
    cind = np.empty(x.nnz, idx)
    cval = np.empty(x.nnz, x.data.dtype)
    _scatter(x, start, cind, cval)
    return cval, cind, cptr.astype(idx)
