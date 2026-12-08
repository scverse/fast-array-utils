# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import pytest

from testing.fast_array_utils import Flags, autocorr_with_permutations, cross_with_permutations


pytest.importorskip("numba")
sparse = pytest.importorskip("scipy.sparse")

from fast_array_utils.graph import cross, gearys_c, morans_i  # noqa: E402


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Literal

    from numpy.typing import NDArray
    from pytest_codspeed import BenchmarkFixture

    from fast_array_utils import types
    from fast_array_utils.graph import Autocorr, PermStats
    from fast_array_utils.typing import CpuArray, GraphLike, RNGLike, SeedLike, ValuesLike
    from testing.fast_array_utils import ArrayType


STATISTICS: dict[Literal["morans_i", "gearys_c"], Callable[..., Autocorr[PermStats | None]]] = {"morans_i": morans_i, "gearys_c": gearys_c}

RTOL = 1e-6
"""Observed statistics: relative to max(|value|, 1e-3) times the feature’s condition number κ."""
WORKING_MEMORY: list[int | str | None] = [None, 1, "40kB", "200 kb", "1MB", "1GiB"]
"""Budgets from one permutation per batch and one column per block up to the defaults, for 2000 cells."""


# Data


def knn_graph(n: int, k: int = 6, *, seed: int = 0, shuffled: bool = True, dtype: type[np.floating] = np.float64) -> types.CSMatrix:
    """Row-normalised kNN graph of random points (squidpy’s transformation)."""
    from scipy.spatial import KDTree

    pts = np.random.default_rng(seed).random((n, 2))
    if not shuffled:  # spatially sorted cells, as most datasets store them
        pts = pts[np.lexsort((pts[:, 1], (pts[:, 0] * 64).astype(int)))]
    _, idx = KDTree(pts).query(pts, k + 1)
    g = sparse.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx[:, 1:].ravel())), shape=(n, n))
    out: types.CSMatrix = sparse.csr_matrix(sparse.diags(1 / np.asarray(g.sum(1)).ravel()) @ g, dtype=dtype)
    return out


def features(n: int, seed: int = 1) -> NDArray[np.float64]:
    """Dense normal, 5 % and 30 % non-zero, constant, and offset by 1e4: every kernel path and the constant case."""
    r = np.random.default_rng(seed)
    sparse5 = (r.random(n) < 0.05) * r.exponential(size=n)
    sparse30 = (r.random(n) < 0.3) * r.exponential(size=n)
    return np.stack([r.normal(size=n), sparse5, sparse30, np.full(n, 2.0), 1e4 + r.normal(size=n)], axis=1)


def permutations(n: int, n_perms: int, seed: int) -> NDArray[np.int64]:
    """Explicit permutation rows (row p moves cell c to position ``rows[p, c]``)."""
    r = np.random.default_rng(seed)
    return np.array([r.permutation(n) for _ in range(n_perms)], dtype=np.int64).reshape(n_perms, n)


# Float64 brute-force reference


def reference(w: NDArray[np.float64], x: NDArray[np.float64], perms: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Moran’s I and Geary’s C of x (cells × features) under each permutation row (row 0: identity), dense W."""
    n = x.shape[0]
    s0 = w.sum()
    moran, geary = np.empty((len(perms), x.shape[1])), np.empty((len(perms), x.shape[1]))
    for p, row in enumerate(perms):
        xp = np.empty_like(x)
        xp[row] = x  # cell c at position row[c]
        z = xp - xp.mean(0)
        css = (z * z).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            moran[p] = n / s0 * np.einsum("ij,ik,jk->k", w, z, z) / css
            diff2 = np.einsum("ij,ijk->k", w, (xp[:, None, :] - xp[None, :, :]) ** 2)
            geary[p] = (n - 1) * diff2 / (2 * s0 * css)
    const = np.ptp(x, axis=0) == 0
    moran[:, const] = geary[:, const] = np.nan
    return moran, geary


def kappa(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.maximum(1.0, np.abs(x).max(0) / np.maximum(x.std(0), 1e-300))


def assert_close(got: NDArray[np.float64], want: NDArray[np.float64], x: NDArray[np.float64]) -> None:
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    err = np.abs(got[ok] - want[ok]) / (np.maximum(np.abs(want[ok]), 1e-3) * kappa(x)[ok])
    assert err.max(initial=0) <= RTOL


# Correctness


def assert_null(perm: PermStats | None, ref: NDArray[np.float64], x: NDArray[np.float64]) -> None:
    """Compare a reduced null with the brute-force values ``ref`` (row 0 observed, then one row per permutation)."""
    assert perm is not None
    ok = ~np.isnan(ref[0])
    obs, sims = ref[0, ok], ref[1:, ok]
    np.testing.assert_allclose(perm.mean[ok], sims.mean(0), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(perm.var[ok], sims.var(0), rtol=1e-5, atol=1e-12)
    # counts lie between the strict and the inclusive brute-force counts, within the observed statistic’s tolerance
    eps = RTOL * np.maximum(np.abs(obs), 1e-3) * kappa(x)[ok]
    for got, strict, inclusive in (
        (perm.count_ge, sims > obs + eps, sims >= obs - eps),
        (perm.count_le, sims < obs - eps, sims <= obs + eps),
        (perm.count_abs_ge, np.abs(sims) > np.abs(obs) + eps, np.abs(sims) >= np.abs(obs) - eps),
    ):
        assert (strict.sum(0) <= got[ok]).all()
        assert (got[ok] <= inclusive.sum(0)).all()
    np.testing.assert_array_equal(perm.count_gt + perm.n_ties, perm.count_ge)
    np.testing.assert_array_equal(perm.count_lt + perm.n_ties, perm.count_le)
    assert not perm.count_ge[~ok].any()


@pytest.mark.array_type(skip=Flags.Gpu | Flags.Disk)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("n_perms", [0, 20])
@pytest.mark.parametrize("relabel", [False, True], ids=["cell-order", "rcm"])
def test_matches_reference(
    array_type: ArrayType[CpuArray | types.DaskArray], dtype: type[np.number], n_perms: int, *, relabel: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_array_utils.graph import _graph

    n = 300
    g = knn_graph(n)
    if relabel:  # cells count as unordered, so permutations relabel them by reverse Cuthill-McKee
        monkeypatch.setattr(_graph, "LOCAL_SPAN", 0)
    assert relabel == bool((_graph.prepare_graph(g, permute=True).position != np.arange(n)).any())
    x = features(n).astype(dtype) if dtype != np.int64 else np.round(features(n) * 3).astype(dtype)
    x64 = x.astype(np.float64)
    perms = permutations(n, n_perms, seed=3)
    xa = array_type(x)
    mor, gea = reference(g.toarray(), x64, np.vstack([np.arange(n)[None], perms]))
    for (statistic, fn), ref in zip(STATISTICS.items(), (mor, gea), strict=True):
        res = autocorr_with_permutations(g, xa, perms, statistic=statistic) if n_perms else fn(g, xa)
        assert_close(res.statistic, ref[0], x64)
        if n_perms:
            assert_null(res.perm, ref, x64)


def int64_indices(g: types.CSMatrix) -> types.CSArray:
    out: types.CSArray = sparse.csr_array(g)
    out.indices, out.indptr = out.indices.astype(np.int64), out.indptr.astype(np.int64)
    assert out.indices.dtype == out.indptr.dtype == np.int64
    return out


@pytest.mark.parametrize(
    "graph_form",
    [
        pytest.param(lambda g: g.astype(np.float32), id="float32-weights"),
        pytest.param(int64_indices, id="int64-indices"),
        pytest.param(lambda g: g.toarray(), id="dense"),
        pytest.param(sparse.csr_array, id="csr_array"),
        pytest.param(sparse.csc_matrix, id="csc"),
    ],
)
def test_graph_forms(graph_form: Callable[[types.CSMatrix], GraphLike]) -> None:
    n = 200
    g, x = knn_graph(n), features(n)
    want = morans_i(g, x, n_perms=20, rng=0)
    got = morans_i(graph_form(g), x, n_perms=20, rng=0)
    assert want.perm is not None
    assert got.perm is not None
    np.testing.assert_allclose(got.statistic, want.statistic, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(got.perm.mean, want.perm.mean, rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize(
    "to_graph",
    [
        pytest.param(lambda b: sparse.csr_matrix(b, dtype=np.int64), id="int64"),
        pytest.param(lambda b: b.astype(np.float16), id="dense-float16"),
        pytest.param(lambda b: b.astype(">f8"), id="dense-big-endian"),
    ],
)
def test_weights_converted(to_graph: Callable[[NDArray[np.float64]], GraphLike]) -> None:
    """Weights in other dtypes are read as float64."""
    n = 200
    g, x = knn_graph(n), features(n)
    binary = (g > 0).toarray().astype(np.float64)
    want = morans_i(binary, x, n_perms=10, rng=0)
    got = morans_i(to_graph(binary), x, n_perms=10, rng=0)
    assert want.perm is not None
    assert got.perm is not None
    assert got.statistic.tobytes() == want.statistic.tobytes()
    assert got.perm.mean.tobytes() == want.perm.mean.tobytes()


@pytest.mark.parametrize("statistic", STATISTICS.values(), ids=STATISTICS.keys())
def test_no_edges(statistic: Callable[..., Autocorr[PermStats | None]]) -> None:
    """A graph without edges gives NaN statistics (S0 = 0)."""
    assert np.isnan(statistic(sparse.csr_matrix((20, 20)), features(20), n_perms=5, rng=0).statistic).all()


def test_unsorted_indices_and_explicit_zeros() -> None:
    n = 200
    g, x = knn_graph(n), features(n)
    messy = sparse.csr_matrix(x)
    messy.data[::7] = 0  # explicit zeros (changes x)
    order = np.random.default_rng(0).permutation  # shuffle each row's entries
    for i in range(n):
        lo, hi = messy.indptr[i], messy.indptr[i + 1]
        p = lo + order(hi - lo)
        messy.indices[lo:hi], messy.data[lo:hi] = messy.indices[p], messy.data[p]
    assert not messy.has_sorted_indices
    np.testing.assert_array_equal(morans_i(g, messy).statistic, morans_i(g, messy.toarray()).statistic)
    gm = g.copy()
    gm.data[::5] = 0
    np.testing.assert_allclose(morans_i(gm, x).statistic, morans_i(sparse.csr_matrix(gm.toarray()), x).statistic, rtol=1e-12, equal_nan=True)


def test_same_rng_same_result() -> None:
    g, x = knn_graph(300, shuffled=True), features(300)
    a = morans_i(g, x, n_perms=50, rng=1)
    b = morans_i(g, x, n_perms=50, rng=np.random.default_rng(1))
    c = morans_i(g, x, n_perms=50, rng=2)
    assert a.perm is not None
    assert b.perm is not None
    assert c.perm is not None
    assert a.perm.mean.tobytes() == b.perm.mean.tobytes()
    assert a.perm.mean.tobytes() != c.perm.mean.tobytes()


def test_byte_identical_across_threads_memory_and_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    import numba

    from fast_array_utils.graph import _autocorr

    batches: set[int] = set()
    perm_batches = _autocorr.perm_batches

    def spy(
        n_perms: int, rng: RNGLike | SeedLike | None, position: NDArray[np.int32], explicit: NDArray[np.integer] | None, batch: int
    ) -> Iterator[NDArray[np.int32]]:
        batches.add(batch)
        return perm_batches(n_perms, rng, position, explicit, batch)

    monkeypatch.setattr(_autocorr, "perm_batches", spy)
    g, x = knn_graph(2000), features(2000)
    outs = set()
    default = numba.get_num_threads()
    try:
        for threads, wm, progress in itertools.product(sorted({1, min(4, numba.config.NUMBA_NUM_THREADS)}), WORKING_MEMORY, [None, lambda _: None]):
            numba.set_num_threads(threads)
            m = morans_i(g, sparse.csr_matrix(x), n_perms=30, rng=1, working_memory=wm, progress=progress)
            gc = gearys_c(g, x, n_perms=30, rng=1, working_memory=wm, progress=progress)
            c = cross(g, x, x[::-1].copy(), n_perms=10, rng=1, analytic=True, working_memory=wm, progress=progress)
            assert m.perm is not None
            assert gc.perm is not None
            assert c.perm is not None
            perm = (m.perm.mean, m.perm.var, gc.perm.mean, gc.perm.var, m.perm.count_ge, gc.perm.count_le, c.perm.mean, c.perm.var)
            outs.add(np.concatenate([m.statistic, gc.statistic, c.cross, *(a.astype(float) for a in perm)]).tobytes())
    finally:
        numba.set_num_threads(default)
    assert len(outs) == 1
    assert {1, 128} < batches  # one permutation per batch, the default, and sizes in between


@pytest.mark.parametrize(
    ("n_perms", "working_memory", "expected"),
    [
        pytest.param(0, None, [], id="no-perms"),
        pytest.param(7, None, [7], id="one-batch"),
        pytest.param(300, None, [128, 256, 300], id="batches"),
        pytest.param(5, 1, [1, 2, 3, 4, 5], id="budget"),
    ],
)
def test_progress_calls(n_perms: int, working_memory: int | None, expected: list[int]) -> None:
    g, x = knn_graph(50), features(50)
    for run in (
        lambda progress: morans_i(g, x, n_perms=n_perms, rng=0, working_memory=working_memory, progress=progress),
        lambda progress: cross(g, x, x, n_perms=n_perms, rng=0, working_memory=working_memory, progress=progress),
    ):
        calls: list[int] = []
        run(calls.append)
        assert calls == expected


def test_concurrent_calls_deterministic() -> None:
    g, x = knn_graph(2000), features(2000)

    def run(_: int) -> bytes:
        r = morans_i(g, x, n_perms=20, rng=4)
        assert r.perm is not None
        return np.concatenate([r.statistic, r.perm.mean, r.perm.count_ge.astype(float)]).tobytes()

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, range(4)))
    assert len(set(results)) == 1
    assert results[0] == run(0)


@pytest.mark.parametrize("seed", range(20))
def test_exact_for_separated_groups(seed: int) -> None:
    """Geary’s C is exactly 0 and Moran’s I exactly 1 for perfectly separated groups (scanpy’s test, seeded)."""
    rng = np.random.default_rng(seed)
    for statistic, size, expected in ((gearys_c, 30, 0.0), (morans_i, 50, 1.0)):
        c = np.zeros(100)
        c[rng.choice(100, size=size, replace=False)] = 1
        b = c.astype(bool)
        g = np.zeros((100, 100))
        g[np.ix_(b, b)] = 1
        g[np.ix_(~b, ~b)] = 1
        for x in (c[:, None], sparse.csr_matrix(c[:, None])):
            assert statistic(sparse.csr_matrix(g), x).statistic[0] == expected


@pytest.mark.parametrize("n", [6, 7])
def test_moments_exact(n: int) -> None:
    """Expectations and variances under randomization against all n! permutations (asymmetric W, no self-loops)."""
    r = np.random.default_rng(11 + n)
    w = r.random((n, n)) * (r.random((n, n)) < 0.6)
    np.fill_diagonal(w, 0)
    x = np.stack([r.normal(size=n), r.exponential(size=n) ** 2, 3.0 + r.normal(size=n)], axis=1)
    mor, gea = reference(w, x, np.array(list(itertools.permutations(range(n)))))
    for statistic, ref in ((morans_i, mor), (gearys_c, gea)):
        res = statistic(sparse.csr_matrix(w), x)
        np.testing.assert_allclose(res.statistic, ref[0], rtol=1e-12)
        np.testing.assert_allclose(res.expected, ref.mean(0), rtol=1e-12)
        np.testing.assert_allclose(res.var_rand, ref.var(0), rtol=1e-10)


def test_self_loops() -> None:
    """The observed statistics use the diagonal; the moments under randomization, which assume none, are NaN."""
    n = 50
    g, x = sparse.csr_matrix(knn_graph(n) + sparse.identity(n)), features(n)  # squidpy’s set_diag=True
    mor, gea = reference(g.toarray(), x, np.arange(n)[None])
    for statistic, ref in ((morans_i, mor), (gearys_c, gea)):
        res = statistic(g, x)
        assert_close(res.statistic, ref[0], x)
        assert np.isnan(res.expected)
        assert np.isnan(res.var_rand).all()


@pytest.mark.parametrize("to_values", [np.asarray, sparse.csr_matrix], ids=["dense", "csr"])
def test_constant_and_nan_features(to_values: Callable[[NDArray[np.float64]], ValuesLike]) -> None:
    n = 100
    x = features(n)
    x[3, 0] = x[0, 1] = np.nan  # a dense and a sparse feature with NaN; feature 3 is constant
    undefined = [0, 1, 3]
    for statistic in (morans_i, gearys_c):
        res = statistic(knn_graph(n), to_values(x), n_perms=10, rng=0)
        assert res.perm is not None
        for values in (res.statistic, res.var_rand):
            assert np.isnan(values[undefined]).all()
            assert not np.isnan(values[[2, 4]]).any()
        for counts in (res.perm.count_ge, res.perm.count_le, res.perm.count_abs_ge, res.perm.n_ties):
            assert not counts[undefined].any()


# Permutations


def test_permutation_rows_uniform() -> None:
    """Every position is equally likely for every cell (χ² over 10⁵ shuffles of 8 cells)."""
    from fast_array_utils.graph._permutations import PERM_BATCH, perm_batches

    n, n_perms = 8, 100_000
    counts = np.zeros((n, n))
    for rows in perm_batches(n_perms, 0, np.arange(n, dtype=np.int32), None, PERM_BATCH):
        assert (np.sort(rows, axis=1) == np.arange(n)).all()
        for c in range(n):
            counts[c] += np.bincount(rows[:, c], minlength=n)
    expected = n_perms / n
    chi2 = ((counts - expected) ** 2 / expected).sum()
    assert chi2 < 120  # 49 degrees of freedom: p ≈ 1e-7


def test_rows_are_numpy_shuffles() -> None:
    """Row p is ``position`` shuffled by NumPy with the p-th generator spawned from ``rng``, for any batch size."""
    from fast_array_utils.graph import _permutations as perm

    pos = np.random.default_rng(0).permutation(500).astype(np.int32)
    whole = np.vstack([b.copy() for b in perm.perm_batches(300, 5, pos, None, perm.PERM_BATCH)])
    np.testing.assert_array_equal(np.vstack([b.copy() for b in perm.perm_batches(300, 5, pos, None, 7)]), whole)
    for p, gen in enumerate(np.random.default_rng(5).spawn(300)):
        row = pos.copy()
        gen.shuffle(row)
        np.testing.assert_array_equal(whole[p], row)


def test_calibration() -> None:
    """Pure noise: the share of p < 0.05 lies in the binomial band, for permutation and analytic p-values."""
    from scipy.stats import norm

    n, n_feats, n_perms = 2000, 400, 199
    g = knn_graph(n)
    x = np.random.default_rng(9).normal(size=(n, n_feats))
    res = morans_i(g, x, n_perms=n_perms, rng=0)
    assert res.perm is not None
    p_perm = (np.minimum(res.perm.count_ge, res.perm.count_le) + 1) / (n_perms + 1) * 2
    p_norm = 2 * norm.sf(np.abs(res.statistic - res.expected) / np.sqrt(res.var_rand))
    lo, hi = 0.05 - 3 * np.sqrt(0.05 * 0.95 / n_feats), 0.05 + 3 * np.sqrt(0.05 * 0.95 / n_feats)
    for p in (p_perm, p_norm):
        assert lo <= (p < 0.05).mean() <= hi


# The bivariate sum


def test_cross_matches_reference() -> None:
    n = 300
    g = knn_graph(n)
    r = np.random.default_rng(5)
    x, y = r.normal(size=(n, 4)).astype(np.float32), r.normal(size=(n, 4)).astype(np.float32)
    perms = permutations(n, 15, seed=2)
    res = cross_with_permutations(g, x, y, perms)
    w, x64, y64 = g.toarray(), x.astype(np.float64), y.astype(np.float64)
    sims = []
    for row in np.vstack([np.arange(n)[None], perms]):
        xp, yp = np.empty_like(x64), np.empty_like(y64)
        xp[row], yp[row] = x64, y64
        sims.append(np.einsum("ij,ik,jk->k", w, xp, yp))
    assert res.perm is not None
    np.testing.assert_allclose(res.cross, sims[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.perm.mean, np.mean(sims[1:], axis=0), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 6, 7])
@pytest.mark.parametrize("diagonal", [True, False], ids=["diag", "no-diag"])
def test_cross_moments_exact(n: int, *, diagonal: bool) -> None:
    """Analytic mean and variance against all n! permutations (asymmetric W, uncentred columns)."""
    r = np.random.default_rng(7 + n)
    w = r.random((n, n)) * (r.random((n, n)) < 0.5)
    if not diagonal:
        np.fill_diagonal(w, 0)
    x, y = r.normal(size=(n, 2)) + np.array([0.0, 3.0]), r.normal(size=(n, 2))
    res = cross(sparse.csr_matrix(w), x, y, analytic=True)
    sims = np.array([np.einsum("ij,ik,jk->k", w, x[list(p)], y[list(p)]) for p in itertools.permutations(range(n))])
    assert res.cross_expected is not None
    assert res.cross_var_rand is not None
    np.testing.assert_allclose(res.cross_expected, sims.mean(0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.cross_var_rand, sims.var(0), rtol=1e-10, atol=1e-12)


def test_abs_ties_opposite_sign() -> None:
    """A permuted value equal to -observed counts in count_abs_ge (a sign-symmetric null: x = [1, 1, -1, -1] on a chain)."""
    g = sparse.diags([1.0, 1.0], [-1, 1], shape=(4, 4), format="csr")
    x = np.array([[1.0], [1.0], [-1.0], [-1.0]])
    perms = np.array(list(itertools.permutations(range(4))))
    sims = np.array([x[np.argsort(row), 0] @ g.toarray() @ x[np.argsort(row), 0] for row in perms])
    assert sorted(set(sims)) == [-6.0, -2.0, 2.0]  # observed 2: -2 is an opposite-sign tie
    res = cross_with_permutations(g, x, x, perms)
    mor = autocorr_with_permutations(g, x, perms, statistic="morans_i")
    assert res.perm is not None
    assert mor.perm is not None
    assert res.perm.count_abs_ge[0] == mor.perm.count_abs_ge[0] == len(perms)
    assert res.perm.count_ge[0] == mor.perm.count_ge[0] == (sims >= 2).sum()
    neg = autocorr_with_permutations(-g, x, perms, statistic="morans_i")  # negative weights: same statistic and ties
    assert neg.perm is not None
    assert neg.perm.n_ties[0] == mor.perm.n_ties[0] > 0


# Invalid input


@pytest.mark.parametrize(
    ("graph", "x", "n_perms", "match"),
    [
        pytest.param(knn_graph(50), features(51), 0, "values", id="rows"),
        pytest.param(sparse.csr_matrix((50, 51)), features(50), 0, "square", id="non-square"),
        pytest.param(knn_graph(50), features(50), -1, "n_perms", id="negative-perms"),
        pytest.param(knn_graph(50), features(50)[:, 0], 0, "values", id="1-d"),
        pytest.param(sparse.csr_matrix((0, 0)), np.empty((0, 1)), 0, "at least one cell", id="no-cells"),
    ],
)
def test_invalid_input(graph: GraphLike, x: ValuesLike, n_perms: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        morans_i(graph, x, n_perms=n_perms)
    with pytest.raises(ValueError, match=match):
        cross(graph, x, x, n_perms=n_perms)


@pytest.mark.parametrize(
    ("graph", "x", "n_perms", "match"),
    [
        pytest.param(knn_graph(50), features(50), 2.5, "integer", id="fractional-perms"),
        pytest.param(knn_graph(50), features(50), 2.0, "integer", id="integral-float-perms"),
        pytest.param(knn_graph(50).tocoo(), features(50), 0, "CSR or CSC", id="coo-graph"),
        pytest.param(knn_graph(50), sparse.coo_matrix(features(50)), 0, "CSR or CSC", id="coo-values"),
        pytest.param(knn_graph(50), sparse.lil_array(features(50)), 0, "CSR or CSC", id="lil-values"),
    ],
)
def test_invalid_type(graph: GraphLike, x: ValuesLike, n_perms: int, match: str) -> None:
    with pytest.raises(TypeError, match=match):
        morans_i(graph, x, n_perms=n_perms)
    with pytest.raises(TypeError, match=match):
        cross(graph, x, x, n_perms=n_perms)


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (1, 1),
        (2**40, 2**40),
        ("512", 512),
        ("3B", 3),
        ("1kB", 10**3),
        ("1KB", 10**3),
        ("1KiB", 2**10),
        ("1.5GB", 15 * 10**8),
        (" 2 gib ", 2**31),
        (".5MiB", 2**19),
        ("1mb", 10**6),
        ("1TB", 10**12),
        ("1TiB", 2**40),
    ],
)
def test_working_memory_parsed(size: int | str, expected: int) -> None:
    from fast_array_utils._validation import parse_bytes

    assert parse_bytes(size) == expected


@pytest.mark.parametrize(
    ("size", "error"),
    [
        pytest.param(0, ValueError, id="zero"),
        pytest.param(-1, ValueError, id="negative"),
        pytest.param("-1GB", ValueError, id="negative-str"),
        pytest.param("0.1B", ValueError, id="below-one-byte"),
        pytest.param("", ValueError, id="empty"),
        pytest.param("GB", ValueError, id="no-number"),
        pytest.param("1 GiBs", ValueError, id="unknown-unit"),
        pytest.param("1e9", ValueError, id="exponent"),
        pytest.param(True, TypeError, id="bool"),
        pytest.param(1.5, TypeError, id="float"),
    ],
)
def test_invalid_working_memory(size: int | str, error: type[Exception]) -> None:
    g, x = knn_graph(50), features(50)
    with pytest.raises(error, match="working_memory"):
        morans_i(g, x, working_memory=size)
    with pytest.raises(error, match="working_memory"):
        cross(g, x, x, working_memory=size)


def test_cross_columns_differ() -> None:
    g, x = knn_graph(50), features(50)
    with pytest.raises(ValueError, match="same number of columns"):
        cross(g, x, x[:, :3])


def test_max_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_array_utils.graph import _autocorr

    monkeypatch.setattr(_autocorr, "MAX_CELLS", 49)
    g, x = knn_graph(50), features(50)
    with pytest.raises(ValueError, match="at most 49"):
        morans_i(g, x)
    with pytest.raises(ValueError, match="at most 49"):
        cross(g, x, x)


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(np.arange(50), id="1-d"),
        pytest.param(np.arange(49)[None], id="narrow"),
        pytest.param(np.zeros((1, 50), np.int64), id="repeated"),
        pytest.param(np.arange(1, 51)[None], id="out-of-range"),
        pytest.param(np.arange(50.0)[None], id="float"),
    ],
)
def test_invalid_permutations(rows: NDArray[np.integer]) -> None:
    g, x = knn_graph(50), features(50)
    with pytest.raises(ValueError, match="permutation"):
        autocorr_with_permutations(g, x, rows, statistic="morans_i")
    with pytest.raises(ValueError, match="permutation"):
        cross_with_permutations(g, x, x, rows)


def test_dask_unknown_chunks() -> None:
    da = pytest.importorskip("dask.array")
    n = 100
    g, x = knn_graph(n), features(n)
    xd = da.from_array(x, chunks=(25, -1))[da.from_array(np.ones(n, dtype=bool), chunks=25)]
    assert np.isnan(xd.shape[0])
    np.testing.assert_array_equal(morans_i(g, xd).statistic, morans_i(g, x).statistic)
    np.testing.assert_array_equal(cross(g, xd, xd).cross, cross(g, x, x).cross)


# CodSpeed benchmarks


def sparse_genes(n: int, n_feats: int, density: float, seed: int = 1) -> types.CSMatrix:
    out: types.CSMatrix = sparse.random(n, n_feats, density=density, format="csr", dtype=np.float32, rng=seed)
    return out


@pytest.mark.benchmark
def test_observed_sparse_benchmark(benchmark: BenchmarkFixture) -> None:
    g, x = knn_graph(20_000, shuffled=False, dtype=np.float32), sparse_genes(20_000, 2_000, 0.02)
    morans_i(g, x)  # warmup: numba compile

    @benchmark
    def call() -> None:
        morans_i(g, x)


@pytest.mark.benchmark
@pytest.mark.parametrize("statistic", STATISTICS.values(), ids=STATISTICS.keys())
def test_observed_dense_benchmark(benchmark: BenchmarkFixture, statistic: Callable[..., Autocorr[PermStats | None]]) -> None:
    g = knn_graph(20_000, shuffled=False, dtype=np.float32)
    x = np.random.default_rng(2).normal(size=(20_000, 256)).astype(np.float32)
    statistic(g, x)

    @benchmark
    def call() -> None:
        statistic(g, x)


@pytest.mark.benchmark
def test_permutations_benchmark(benchmark: BenchmarkFixture) -> None:
    g = knn_graph(10_000, shuffled=True, dtype=np.float32)
    x = sparse.hstack([sparse_genes(10_000, 150, 0.03), sparse_genes(10_000, 50, 0.4, seed=3)], format="csr")
    morans_i(g, x, n_perms=4, rng=0)

    @benchmark
    def call() -> None:
        morans_i(g, x, n_perms=10, rng=0)


def pairs(n: int, n_pairs: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    r = np.random.default_rng(4)
    return r.normal(size=(n, n_pairs)).astype(np.float32), r.normal(size=(n, n_pairs)).astype(np.float32)


@pytest.mark.benchmark
@pytest.mark.parametrize("analytic", [False, True], ids=["sum", "analytic"])
def test_cross_benchmark(benchmark: BenchmarkFixture, *, analytic: bool) -> None:
    g = knn_graph(10_000, shuffled=False, dtype=np.float32)
    x, y = pairs(10_000, 500)
    cross(g, x, y, analytic=analytic)

    @benchmark
    def call() -> None:
        cross(g, x, y, analytic=analytic)


@pytest.mark.benchmark
def test_cross_permutations_benchmark(benchmark: BenchmarkFixture) -> None:
    g = knn_graph(10_000, shuffled=False, dtype=np.float32)
    x, y = pairs(10_000, 100)
    cross(g, x, y, n_perms=4, rng=0)

    @benchmark
    def call() -> None:
        cross(g, x, y, n_perms=16, rng=0)


@pytest.mark.benchmark
def test_autocorr_threaded_benchmark(benchmark: BenchmarkFixture) -> None:
    """Calls from worker threads only overlap if numba releases the GIL."""
    graphs = [knn_graph(20_000, seed=s, shuffled=False, dtype=np.float32) for s in range(4)]
    x = sparse_genes(20_000, 500, 0.02)
    morans_i(graphs[0], x)

    @benchmark
    def call() -> None:
        with ThreadPoolExecutor(len(graphs)) as pool:
            list(pool.map(lambda g: morans_i(g, x), graphs))
