# SPDX-License-Identifier: MPL-2.0
"""Permutations of the cells (generated in a kernel from one key each) and the running reduction of a null."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np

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
KEY_LIMIT = 2**63
"""Keys are drawn uniformly from [0, KEY_LIMIT)."""
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
"""splitmix64’s increment."""
MIX1, MIX2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
"""splitmix64’s multipliers."""
LOW32 = np.uint64(0xFFFFFFFF)


@numba.njit(nogil=True, cache=True)
def _splitmix64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Advance a splitmix64 stream (Steele, Lea and Flood 2014): return (next state, 64 random bits)."""
    state += GOLDEN
    z = state
    z = (z ^ (z >> np.uint64(30))) * MIX1
    z = (z ^ (z >> np.uint64(27))) * MIX2
    return state, z ^ (z >> np.uint64(31))


@njit
def _random_perms(keys: NDArray[np.uint64], position: NDArray[np.int32], out: NDArray[np.int32]) -> None:
    """Fill ``out[b]`` with ``position`` shuffled by a uniform random permutation drawn from the stream of ``keys[b]``.

    Fisher-Yates with unbiased bounded draws (Lemire 2019: 32-bit multiply-shift, rejecting the ``2**32 mod bound``
    lowest products). Each row depends on its key only, never on the threads or the batching.
    """
    n = position.shape[0]
    for b in numba.prange(keys.shape[0]):
        row = out[b]
        row[:] = position
        state = keys[b]
        for i in range(n - 1, 0, -1):
            bound = np.uint64(i + 1)
            threshold = (LOW32 + np.uint64(1) - bound) % bound  # 2**32 mod bound: products below it are rejected
            while True:
                state, z = _splitmix64(state)
                m = (z >> np.uint64(32)) * bound
                if (m & LOW32) >= threshold:
                    break
            j = m >> np.uint64(32)
            row[i], row[j] = row[j], row[i]


def perm_batches(
    n_perms: int, rng: RNGLike | SeedLike | None, position: NDArray[np.int32], explicit: NDArray[np.integer] | None, batch: int
) -> Iterator[NDArray[np.int32]]:
    """Yield permutation rows (cell → graph position), ``batch`` at a time.

    ``default_rng(rng)`` draws one 64-bit key per permutation, and a kernel shuffles each row from its key.
    ``explicit`` rows (cell c → ``explicit[p, c]``, for tests that pin another stream) replace the keys.
    """
    if explicit is not None:
        for first in range(0, explicit.shape[0], batch):
            yield position[explicit[first : first + batch]]
        return
    keys = np.random.default_rng(rng).integers(0, KEY_LIMIT, size=n_perms, dtype=np.int64).view(np.uint64)
    buf = np.empty((min(batch, n_perms), position.shape[0]), np.int32)
    for first in range(0, n_perms, batch):
        batch_keys = keys[first : first + batch]
        _random_perms(batch_keys, position, buf[: len(batch_keys)])
        yield buf[: len(batch_keys)]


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
