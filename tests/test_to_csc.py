# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest


if TYPE_CHECKING:
    from fast_array_utils import types


sparse = pytest.importorskip("scipy.sparse")
numba = pytest.importorskip("numba")

from fast_array_utils.conv.scipy import to_csc  # noqa: E402


def assert_same(got: types.CSBase, want: types.CSBase) -> None:
    assert type(got).__name__ == type(want).__name__
    assert got.dtype == want.dtype
    assert got.indptr.dtype == want.indptr.dtype
    assert got.indices.dtype == want.indices.dtype
    np.testing.assert_array_equal(got.indptr, want.indptr)
    np.testing.assert_array_equal(got.indices, want.indices)
    assert got.data.tobytes() == want.data.tobytes()


@pytest.mark.parametrize("cls", ["csr_matrix", "csr_array"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("threads", [1, 4])
def test_to_csc_matches_scipy(cls: str, dtype: type[np.number], threads: int) -> None:
    x = getattr(sparse, cls)(sparse.random(3000, 700, density=0.02, format="csr", dtype=np.float64, rng=0).astype(dtype))
    x.data[::5] = 0  # explicit zeros stay, as in scipy
    default = numba.get_num_threads()
    try:
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        got = to_csc(x)
    finally:
        numba.set_num_threads(default)
    assert_same(got, x.tocsc())


def test_to_csc_unsorted_and_duplicates() -> None:
    x = sparse.csr_matrix((np.array([1.0, 2.0, 3.0]), np.array([2, 0, 2]), np.array([0, 3, 3])), shape=(2, 3))
    assert_same(to_csc(x), x.tocsc())


def test_to_csc_of_csc_is_identity() -> None:
    x = sparse.random(50, 40, density=0.1, format="csc", rng=0)
    assert to_csc(x) is x
