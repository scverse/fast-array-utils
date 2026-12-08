# SPDX-License-Identifier: MPL-2.0
"""Permutations of the cells (one spawned NumPy generator each, shuffled in a kernel) and the running reduction of a null."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np
from numba.np.random.random_methods import random_interval
from numba.typed import List

from ..numba import njit
from ._types import PermStats


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import NDArray

    from ..typing import RNGLike, SeedLike


__all__ = ["PERM_BATCH", "TIE_RTOL", "NullSums", "perm_batches"]


PERM_BATCH = 128
"""Permutations generated and summed together (fewer if ``working_memory`` is small)."""
TIE_RTOL = 1e-10
"""A permuted value within this tolerance of the observed one, relative to its absolute terms, is a tie."""


@njit
def _random_perms(rngs: List[np.random.Generator], position: NDArray[np.int32], out: NDArray[np.int32]) -> None:
    """Fill ``out[b]`` with ``position`` shuffled by ``rngs[b]``, exactly as ``rngs[b].shuffle`` does.

    Fisher-Yates with NumPy’s bounded draws, so each row depends on its generator only, never on the threads or the batching.
    """
    for b in numba.prange(out.shape[0]):
        row = out[b]
        row[:] = position
        bits = rngs[np.intp(b)].bit_generator  # prange indices are unsigned, typed lists take intp
        for i in range(row.shape[0] - 1, 0, -1):
            j = np.intp(random_interval(bits, np.uint64(i)))
            row[i], row[j] = row[j], row[i]


def perm_batches(
    n_perms: int, rng: RNGLike | SeedLike | None, position: NDArray[np.int32], explicit: NDArray[np.integer] | None, batch: int
) -> Iterator[NDArray[np.int32]]:
    """Yield permutation rows (cell → graph position), ``batch`` at a time.

    ``default_rng(rng)`` spawns one generator per permutation, and a kernel shuffles each row with its generator.
    ``explicit`` rows (cell c → ``explicit[p, c]``, for tests that pin another stream) replace the generators.
    """
    if explicit is not None:
        for first in range(0, explicit.shape[0], batch):
            yield position[explicit[first : first + batch]]
        return
    parent = np.random.default_rng(rng)
    buf = np.empty((min(batch, n_perms), position.shape[0]), np.int32)
    for first in range(0, n_perms, batch):
        rngs = List(parent.spawn(min(batch, n_perms - first)))  # successive spawns continue one sequence of children
        _random_perms(rngs, position, buf[: len(rngs)])
        yield buf[: len(rngs)]


class NullSums:
    """Running reduction of one statistic’s permutation null against its observed values, batch by batch.

    The sums add one permutation at a time, so they don’t depend on the batch size.
    After each batch, ``progress`` gets the number of permutations added so far.
    """

    def __init__(self, observed: NDArray[np.float64], scale: NDArray[np.float64], progress: Callable[[int], object] | None) -> None:
        self.observed = observed
        self.progress = progress
        self.tol = TIE_RTOL * np.abs(scale)
        self.abs_floor = np.abs(observed) - self.tol  # tolerance on the absolute values: -observed ties too
        n_feats = observed.shape[0]
        self.n = 0
        self.sum_d, self.sum_d2 = np.zeros(n_feats), np.zeros(n_feats)
        self.ge, self.le, self.abs_ge, self.ties = (np.zeros(n_feats, np.int64) for _ in range(4))

    def add(self, sims: NDArray[np.float64]) -> None:
        """Add a batch of permuted values (permutations × features)."""
        d = sims - self.observed
        tie = np.abs(d) <= self.tol
        with np.errstate(invalid="ignore"):
            for row in d:
                self.sum_d += row
                self.sum_d2 += row * row
        self.ge += ((d > 0) | tie).sum(0)
        self.le += ((d < 0) | tie).sum(0)
        self.abs_ge += (np.abs(sims) >= self.abs_floor).sum(0)
        self.ties += tie.sum(0)
        self.n += sims.shape[0]
        if self.progress is not None:
            self.progress(self.n)

    def stats(self) -> PermStats:
        """Return the reduced null."""
        with np.errstate(invalid="ignore"):
            mean_d = self.sum_d / self.n
            var = np.maximum(self.sum_d2 / self.n - mean_d**2, 0.0)
        return PermStats(
            n_perms=self.n,
            count_ge=self.ge,
            count_le=self.le,
            count_gt=self.ge - self.ties,
            count_lt=self.le - self.ties,
            count_abs_ge=self.abs_ge,
            n_ties=self.ties,
            mean=self.observed + mean_d,
            var=var,
        )
