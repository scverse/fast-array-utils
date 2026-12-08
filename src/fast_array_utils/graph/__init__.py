# SPDX-License-Identifier: MPL-2.0
r"""Statistics of features over a weights graph between cells (requires :doc:`numba <numba:index>` and :mod:`scipy`).

squidpy and liana pass a spatial neighbour graph, scanpy the kNN graph of the expression.
For values :math:`x` of :math:`n` cells and weights :math:`w_{ij}` with sum :math:`S_0`:

.. math::

    I = \frac{n}{S_0} \frac{\sum_{ij} w_{ij} (x_i - \bar x)(x_j - \bar x)}{\sum_i (x_i - \bar x)^2},
    \qquad
    C = \frac{n - 1}{2 S_0} \frac{\sum_{ij} w_{ij} (x_i - x_j)^2}{\sum_i (x_i - \bar x)^2}.

Permutation tests move the cells’ values over the fixed graph.
Results are byte-identical for any number of threads and any ``working_memory``, and depend only on the inputs and ``rng``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from ._types import Autocorr, Cross, PermStats


if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    from fast_array_utils.typing import GraphLike, RNGLike, SeedLike, ValuesLike


__all__ = ["Autocorr", "Cross", "PermStats", "cross", "gearys_c", "morans_i"]


@overload
def morans_i(
    graph: GraphLike,
    x: ValuesLike,
    /,
    *,
    n_perms: Literal[0] = 0,
    rng: RNGLike | SeedLike | None = None,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Autocorr[None]: ...
@overload
def morans_i(
    graph: GraphLike,
    x: ValuesLike,
    /,
    *,
    n_perms: int,
    rng: RNGLike | SeedLike | None = None,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Autocorr[PermStats | None]: ...
def morans_i(
    graph: GraphLike,
    x: ValuesLike,
    /,
    *,
    n_perms: int = 0,
    rng: RNGLike | SeedLike | None = None,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Autocorr[PermStats | None]:
    r"""Compute Moran’s I of every feature over a graph, optionally with a permutation null.

    Parameters
    ----------
    graph
        Cells × cells weights: :class:`numpy.ndarray`, or scipy sparse CSR or CSC (matrix or array).
        Used as given, so normalise it first if wanted (squidpy row-normalises; scanpy passes connectivities as they are).
        The moments under randomization assume no self-loops and are NaN if the diagonal isn’t zero.
    x
        Cells × features values: :class:`numpy.ndarray`, scipy sparse CSR or CSC, or a dask array of those (computed).
        float32 is read without conversion; other dtypes are converted to float64.
    n_perms
        Number of permutations of the cells, shared by all features.
        0 computes the observed statistic and its moments under randomization only.
    rng
        Seed or generator. Permutation p shuffles the cells as ``default_rng(rng).spawn(n_perms)[p].shuffle`` does
        (see :meth:`numpy.random.Generator.spawn`), so it doesn’t depend on the others.
        ``None`` draws fresh entropy, so pass a seed for reproducible nulls.
    working_memory
        Bytes for the buffers that a larger budget makes faster, as an int or a string such as ``"2GiB"`` or ``"1.5GB"``
        (SI units are powers of 1000, IEC units powers of 1024, as in :func:`dask.utils.parse_bytes`).
        Half of it holds the dense column block (at most 384 MiB, and at least one column),
        the rest a batch of permutations (at most 128, and at least one):
        two int32 per cell for each permutation and its inverse, and the dense kernels’ partial sums.
        Memory needed at any budget comes on top: the values, the graph and its prepared copy, the per-feature arrays
        and outputs, and the sparse kernels’ scratch (one value per cell and thread).
        For example, Moran’s I of 100 genes on 8.7M cells with 16 threads peaks at 4.0 GiB without permutations,
        at 4.5 GiB with 100 permutations and ``"1GiB"``, and at 10 GiB with ``None``.
        ``None`` uses blocks of 384 MiB and batches of 128 (about 1 KiB per cell). Results don’t depend on it.
    progress
        Called in the calling thread with the number of permutations done so far, after each batch of them
        (see ``working_memory``; ``n_perms`` in the last call, and never without permutations), e.g. to advance a progress bar.

    Returns
    -------
    Per feature: the statistic, its moments under randomization and, with permutations, its null (:class:`PermStats`).
    A constant feature, or one with NaN values, gets NaN statistics and zero counts.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy import sparse
    >>> from fast_array_utils import graph
    >>> weights = sparse.diags([1.0, 1.0], [-1, 1], shape=(6, 6), format="csr")  # a chain of 6 cells
    >>> x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    >>> res = graph.morans_i(weights, x, n_perms=99, rng=0)
    >>> float(res.statistic[0].round(3)), res.perm.n_perms
    (0.6, 99)
    """
    from ._autocorr import autocorr_

    return autocorr_(graph, x, geary=False, n_perms=n_perms, rng=rng, working_memory=working_memory, progress=progress, explicit=None)


@overload
def gearys_c(
    graph: GraphLike,
    x: ValuesLike,
    /,
    *,
    n_perms: Literal[0] = 0,
    rng: RNGLike | SeedLike | None = None,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Autocorr[None]: ...
@overload
def gearys_c(
    graph: GraphLike,
    x: ValuesLike,
    /,
    *,
    n_perms: int,
    rng: RNGLike | SeedLike | None = None,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Autocorr[PermStats | None]: ...
def gearys_c(
    graph: GraphLike,
    x: ValuesLike,
    /,
    *,
    n_perms: int = 0,
    rng: RNGLike | SeedLike | None = None,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Autocorr[PermStats | None]:
    """Compute Geary’s C of every feature over a graph, optionally with a permutation null.

    Parameters and result as in :func:`morans_i`.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy import sparse
    >>> from fast_array_utils import graph
    >>> weights = sparse.diags([1.0, 1.0], [-1, 1], shape=(6, 6), format="csr")  # a chain of 6 cells
    >>> x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    >>> float(graph.gearys_c(weights, x).statistic[0].round(3))
    0.143
    """
    from ._autocorr import autocorr_

    return autocorr_(graph, x, geary=True, n_perms=n_perms, rng=rng, working_memory=working_memory, progress=progress, explicit=None)


@overload
def cross(
    graph: GraphLike,
    x: ValuesLike,
    y: ValuesLike,
    /,
    *,
    n_perms: Literal[0] = 0,
    rng: RNGLike | SeedLike | None = None,
    analytic: bool = False,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Cross[None]: ...
@overload
def cross(
    graph: GraphLike,
    x: ValuesLike,
    y: ValuesLike,
    /,
    *,
    n_perms: int,
    rng: RNGLike | SeedLike | None = None,
    analytic: bool = False,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Cross[PermStats | None]: ...
def cross(
    graph: GraphLike,
    x: ValuesLike,
    y: ValuesLike,
    /,
    *,
    n_perms: int = 0,
    rng: RNGLike | SeedLike | None = None,
    analytic: bool = False,
    working_memory: int | str | None = None,
    progress: Callable[[int], object] | None = None,
) -> Cross[PermStats | None]:
    r"""Compute the bivariate sum :math:`\sum_{ij} w_{ij} x_{ik} y_{jk}` of every column pair k, optionally with a null.

    x and y are moved together by the same permutations of the cells.
    liana’s global bivariate Moran’s R is ``cross(weights, y_z, x_z)`` on its standardised values,
    and Lee’s L uses the graph :math:`W^\top W` (both divided as liana does).

    Parameters
    ----------
    graph
        Cells × cells weights, as in :func:`morans_i`; self-loops are allowed.
    x, y
        Cells × pairs values with the same number of columns, as in :func:`morans_i` (sparse input is densified);
        float32 is read without conversion.
    n_perms, rng
        As in :func:`morans_i`.
    working_memory
        As in :func:`morans_i`; the dense column blocks of x and y share its half.
    progress
        As in :func:`morans_i`.
    analytic
        Also compute the sum’s exact mean and variance over all permutations of the cells
        (an analytic z-score is ``(cross - cross_expected) / sqrt(cross_var_rand)``).
        Costs about one more pass over the graph.

    Returns
    -------
    The sum per pair, its exact moments (``analytic=True``) and its null (with permutations).
    """
    from ._autocorr import cross_

    return cross_(graph, x, y, n_perms=n_perms, rng=rng, analytic=analytic, working_memory=working_memory, progress=progress, explicit=None)
