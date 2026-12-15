# SPDX-License-Identifier: MPL-2.0
"""Utilities only for sparse matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never, overload
from warnings import warn

import numpy as np


if TYPE_CHECKING:
    from typing import Literal

    import pandas as pd
    from numpy.typing import DTypeLike, NDArray
    from optype.numpy import ToDType

    from ... import types


__all__ = ["sparse_indicator", "to_csc", "to_csr", "to_dense"]


@overload
def sparse_indicator[DT: np.number | np.bool = np.float64](
    codes: NDArray[np.integer], n_categories: int, /, *, dtype: ToDType[DT] = ...
) -> types.csr_array[DT]: ...
@overload
def sparse_indicator[C: (str, int, float, object), DT: np.number | np.bool = np.float64](
    categorical: pd.Categorical[C], /, *, dtype: ToDType[DT] = ...
) -> types.csr_array[DT]: ...
@overload  # dtype not statically known, e.g. a string
def sparse_indicator(codes: NDArray[np.integer], n_categories: int, /, *, dtype: DTypeLike) -> types.csr_array[np.number | np.bool]: ...
@overload
def sparse_indicator[C: (str, int, float, object)](categorical: pd.Categorical[C], /, *, dtype: DTypeLike) -> types.csr_array[np.number | np.bool]: ...
def sparse_indicator[C: (str, int, float, object)](
    codes: NDArray[np.integer] | pd.Categorical[C], n_categories: int | None = None, /, *, dtype: DTypeLike = np.float64
) -> types.csr_array[np.number | np.bool]:
    """One-hot encode category codes as a sparse ``(n_obs, n_categories)`` indicator matrix.

    Row ``i`` has a single ``1`` in column ``codes[i]``. A negative code (missing label) leaves its row empty.

    Parameters
    ----------
    codes
        Integer category code per observation, or a :class:`pandas.Categorical`,
        in which case ``n_categories`` is taken from it.
    n_categories
        Number of columns. Required when passing ``codes``.
    dtype
        Data type of the stored ones.

    Returns
    -------
    A :class:`scipy.sparse.csr_array`.

    Example
    -------
    >>> import numpy as np
    >>> ind = sparse_indicator(np.array([0, 2, -1, 2]), 3)
    >>> ind.toarray()
    array([[1., 0., 0.],
           [0., 0., 1.],
           [0., 0., 0.],
           [0., 0., 1.]])

    Its transpose sums values per category:

    >>> ind.T @ np.array([1.0, 2.0, 3.0, 4.0])
    array([1., 0., 6.])
    """
    from scipy.sparse import csr_array

    if n_categories is not None:
        c, n = np.asarray(codes), n_categories
    elif not isinstance(codes, np.ndarray):
        c, n = np.asarray(codes.codes), len(codes.categories)
    else:
        msg = "n_categories is required when passing codes"
        raise TypeError(msg)
    if not np.issubdtype(c.dtype, np.integer):
        msg = f"codes must be integers, got {c.dtype}"
        raise TypeError(msg)
    if c.size > 0 and c.max() >= n:
        msg = f"code {c.max()} is out of range for {n} categories"
        raise ValueError(msg)
    keep = c >= 0
    idx = np.int32 if c.size <= np.iinfo(np.int32).max else np.int64
    if keep.all():  # no missing labels: the row pointers are just the row numbers
        indptr, indices = np.arange(c.size + 1, dtype=idx), c.astype(idx, copy=False)
    else:
        indptr, indices = np.zeros(c.size + 1, dtype=idx), c[keep].astype(idx)
        np.cumsum(keep, out=indptr[1:])
    out = csr_array((np.ones(indices.size, dtype=dtype), indices, indptr), shape=(c.size, n))
    out.has_sorted_indices = True
    return out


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
