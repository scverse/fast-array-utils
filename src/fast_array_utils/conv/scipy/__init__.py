# SPDX-License-Identifier: MPL-2.0
"""Utilities only for sparse matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never, overload
from warnings import warn

import numpy as np


if TYPE_CHECKING:
    from typing import Literal

    from numpy.typing import NDArray

    from ... import types


__all__ = ["to_csc", "to_csr", "to_dense"]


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


@overload
def to_csc(x: types.spmatrix, /) -> types.csc_matrix: ...
@overload
def to_csc(x: types.sparray, /) -> types.csc_array: ...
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
    return _convert(x, "csc")


@overload
def to_csr(x: types.spmatrix, /) -> types.csr_matrix: ...
@overload
def to_csr(x: types.sparray, /) -> types.csr_array: ...
def to_csr(x: types.spmatrix | types.sparray, /) -> types.csr_matrix | types.csr_array:
    """Convert a CSC matrix or array to CSR in parallel, with the same result as ``x.tocsr()``.

    The result is the same for any number of threads. Other formats are converted with ``x.tocsr()``.
    Column blocks run in parallel only while (columns / 16384) × rows stays below 2²², so a matrix with more than 2²¹ rows
    converts in one block. Without numba, it calls ``x.tocsr()``.

    Parameters
    ----------
    x
        A scipy sparse matrix or array.

    Returns
    -------
    A CSR matrix for a matrix, a CSR array for an array.
    """
    return _convert(x, "csr")


@overload
def _convert(x: types.spmatrix | types.sparray, fmt: Literal["csr"]) -> types.csr_matrix | types.csr_array: ...
@overload
def _convert(x: types.spmatrix | types.sparray, fmt: Literal["csc"]) -> types.csc_matrix | types.csc_array: ...
def _convert(x: types.spmatrix | types.sparray, fmt: Literal["csr", "csc"]) -> types.CSBase:
    from ... import types

    if not isinstance(x, types.CSBase) or x.format == fmt:
        return x.asformat(fmt)
    try:
        from ._transpose import compressed_transpose
    except ImportError:
        warn("numba is not installed; falling back to slow conversion", RuntimeWarning, stacklevel=3)
        return x.asformat(fmt)

    # x’s structure, transposed, is x.T in x’s format; `.T` then switches format without copying
    out = type(x)(compressed_transpose(x), shape=x.shape[::-1]).T
    out.has_sorted_indices = True
    return out
