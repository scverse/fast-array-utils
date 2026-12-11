# SPDX-License-Identifier: MPL-2.0
"""Utilities only for sparse matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never
from warnings import warn

import numpy as np


if TYPE_CHECKING:
    from typing import Literal

    from numpy.typing import NDArray

    from ... import types


__all__ = ["to_csc", "to_dense"]


def to_dense(x: types.spmatrix | types.sparray, order: Literal["C", "F"] = "C") -> NDArray[np.generic]:
    """Convert a sparse matrix to a dense matrix.

    Parameters
    ----------
    x
        Input matrix.
    order
        The order of the output matrix.

    Returns
    -------
    Dense matrix form of ``x``

    """
    try:
        from ._to_dense import _to_dense_csc_numba, _to_dense_csr_numba
    except ImportError:
        warn("numba is not installed; falling back to slow conversion", RuntimeWarning, stacklevel=2)
        return x.toarray(order=order)

    from ... import types

    if not isinstance(x, types.CSBase):  # pragma: no cover
        return x.toarray(order=order)
    out = np.zeros(x.shape, dtype=x.dtype, order=order)
    if x.format == "csr":
        _to_dense_csr_numba(x, out)
    elif x.format == "csc":
        _to_dense_csc_numba(x, out)
    else:
        assert_never(x.format)
    return out


def to_csc(x: types.spmatrix | types.sparray, /) -> types.csc_matrix | types.csc_array:
    """Convert a CSR matrix or array to CSC in parallel, with the same result as ``x.tocsc()``.

    The result is the same for any number of threads. Other formats are converted with ``x.tocsc()``.
    Row blocks run in parallel only while (rows / 16384) × columns stays below 2²², so a matrix with more than 2²¹ columns
    converts in one block. Without numba, it calls ``x.tocsc()``.

    Parameters
    ----------
    x
        A scipy sparse matrix or array.

    Returns
    -------
    A CSC matrix for a matrix, a CSC array for an array.
    """
    from ... import types

    if not isinstance(x, types.csr_matrix | types.csr_array):
        return x.tocsc()
    try:
        from ._to_csc import csr_to_csc
    except ImportError:
        warn("numba is not installed; falling back to slow conversion", RuntimeWarning, stacklevel=2)
        return x.tocsc()

    cls = types.csc_array if isinstance(x, types.sparray) else types.csc_matrix
    out = cls(csr_to_csc(x), shape=x.shape)
    out.has_sorted_indices = True
    return out
