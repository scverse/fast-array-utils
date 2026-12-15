# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from contextlib import nullcontext
from importlib.util import find_spec
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from fast_array_utils.conv.scipy import sparse_indicator, to_csc, to_csr, to_dense
from testing.fast_array_utils import Flags


if TYPE_CHECKING:
    from typing import Literal

    from pytest_codspeed import BenchmarkFixture

    from fast_array_utils.types import CSBase
    from testing.fast_array_utils import ArrayType
    from testing.fast_array_utils._array_type import _DTypeLikeNum


pytestmark = [pytest.mark.skipif(not find_spec("scipy"), reason="scipy not installed")]


WARNS_NUMBA = pytest.warns(RuntimeWarning, match="numba is not installed; falling back to slow conversion")


@pytest.fixture(scope="session", params=["csr", "csc"])
def sp_fmt(request: pytest.FixtureRequest) -> Literal["csr", "csc"]:
    return cast('Literal["csr", "csc"]', request.param)


@pytest.fixture(scope="session", params=["array", "matrix"])
def sp_container(request: pytest.FixtureRequest) -> Literal["array", "matrix"]:
    return cast('Literal["array", "matrix"]', request.param)


@pytest.fixture(scope="session", params=[np.float32, np.float64])
def dtype(request: pytest.FixtureRequest) -> type[np.float32 | np.float64]:
    return cast("type[np.float32 | np.float64]", request.param)


@pytest.mark.array_type(select=Flags.Sparse, skip=Flags.Dask | Flags.Disk | Flags.Gpu)
@pytest.mark.parametrize("order", ["C", "F"])
def test_to_dense(array_type: ArrayType[CSBase, None], order: Literal["C", "F"], dtype: _DTypeLikeNum) -> None:
    mat = array_type.random((10, 10), density=0.1, dtype=dtype)
    with WARNS_NUMBA if not find_spec("numba") else nullcontext():
        arr = to_dense(mat, order=order)
    assert arr.flags[order]
    assert arr.dtype == mat.dtype
    np.testing.assert_equal(arr, mat.toarray(order=order))


def convert(mat: CSBase, fmt: Literal["csr", "csc"]) -> CSBase:
    return to_csr(mat) if fmt == "csr" else to_csc(mat)


def assert_same_cs(got: CSBase, want: CSBase) -> None:
    assert type(got) is type(want)
    for a, b in ((got.indptr, want.indptr), (got.indices, want.indices), (got.data, want.data)):
        assert a.dtype == b.dtype
        assert a.tobytes() == b.tobytes()


@pytest.mark.array_type(select=Flags.Sparse, skip=Flags.Dask | Flags.Disk | Flags.Gpu)
@pytest.mark.parametrize("shape", [(300, 40), (40, 300)])
def test_to_cs(
    array_type: ArrayType[CSBase, None], sp_fmt: Literal["csr", "csc"], shape: tuple[int, int], dtype: _DTypeLikeNum, monkeypatch: pytest.MonkeyPatch
) -> None:
    mat = array_type.random(shape, density=0.2, dtype=dtype)
    mat.data[:] = np.arange(1, mat.nnz + 1)
    mat.data[::5] = 0  # explicit zeros stay, as in scipy
    if not find_spec("numba"):
        with WARNS_NUMBA if mat.format != sp_fmt else nullcontext():
            assert_same_cs(convert(mat, sp_fmt), mat.asformat(sp_fmt))
        return
    import numba

    from fast_array_utils.conv.scipy import _transpose

    monkeypatch.setattr(_transpose, "BLOCK_SIZE", 32)  # several blocks
    default = numba.get_num_threads()
    try:
        for n in {1, min(4, numba.config.NUMBA_NUM_THREADS)}:
            numba.set_num_threads(n)
            assert_same_cs(convert(mat, sp_fmt), mat.asformat(sp_fmt))
    finally:
        numba.set_num_threads(default)


def test_to_cs_unsorted_and_duplicates(sp_fmt: Literal["csr", "csc"]) -> None:
    from scipy import sparse

    # input in the other format, with unsorted and duplicate minor indices
    data, indices, indptr = np.array([1.0, 2.0, 3.0]), np.array([2, 0, 2]), np.array([0, 3, 3])
    if sp_fmt == "csc":
        mat: CSBase = sparse.csr_matrix((data, indices, indptr), shape=(2, 3))
    else:
        mat = sparse.csc_matrix((data, indices, indptr), shape=(3, 2))
    with WARNS_NUMBA if not find_spec("numba") else nullcontext():
        assert_same_cs(convert(mat, sp_fmt), mat.asformat(sp_fmt))


@pytest.mark.parametrize("kind", ["codes", "categorical"])
def test_sparse_indicator(kind: Literal["codes", "categorical"]) -> None:
    if kind == "codes":
        codes = np.array([1, -1, 0, 1])  # one missing, category 2 unused
        ind, ind32 = sparse_indicator(codes, 3), sparse_indicator(codes, 3, dtype=np.float32)
    else:
        pd = pytest.importorskip("pandas")
        cat = pd.Categorical(["b", None, "a", "b"], categories=["a", "b", "c"])
        ind, ind32 = sparse_indicator(cat), sparse_indicator(cat, dtype=np.float32)
    assert ind.format == "csr"
    np.testing.assert_array_equal(ind.toarray(), [[0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert ind32.dtype == np.float32


def test_sparse_indicator_no_missing() -> None:
    np.testing.assert_array_equal(sparse_indicator(np.array([2, 0]), 3).toarray(), [[0, 0, 1], [1, 0, 0]])


def test_sparse_indicator_invalid() -> None:
    with pytest.raises(TypeError, match=r"n_categories is required"):
        sparse_indicator(np.array([0, 1]))  # type: ignore[call-overload]
    with pytest.raises(TypeError, match=r"must be integers"):
        sparse_indicator(np.array([0.7, 1.2]), 2)
    with pytest.raises(ValueError, match=r"out of range"):
        sparse_indicator(np.array([0, 5]), 3)


@pytest.mark.benchmark
@pytest.mark.array_type(select=Flags.Sparse, skip=Flags.Dask | Flags.Disk | Flags.Gpu)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.skipif(not find_spec("numba"), reason="numba not installed")
def test_to_dense_benchmark(
    benchmark: BenchmarkFixture,
    array_type: ArrayType[CSBase, None],
    order: Literal["C", "F"],
    dtype: _DTypeLikeNum,
) -> None:
    mat = array_type.random((10_000, 10_000), dtype=dtype)
    to_dense(mat, order=order)  # warmup: numba compile
    benchmark(to_dense, mat, order=order)
