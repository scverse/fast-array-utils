# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


__all__ = ["Autocorr", "PermStats"]


@dataclass(frozen=True)
class PermStats:
    """Permutation null of one statistic, reduced per feature.

    Counts compare each permuted value with the observed one.
    A permuted value within a relative tolerance of 1e-10 of the observed one
    (on the scale of the statistic’s absolute terms) is a tie and counts on both sides,
    so the counts don’t depend on rounding.
    A statistic that is NaN (a constant feature, or one with NaN values) gets zero counts,
    so mask p-values computed from them with ``np.isnan(statistic)``.
    """

    n_perms: int
    """Number of permutations."""
    count_ge: NDArray[np.int64]
    """Permuted ≥ observed (ties included)."""
    count_le: NDArray[np.int64]
    """Permuted ≤ observed (ties included)."""
    count_gt: NDArray[np.int64]
    """Permuted > observed, ties excluded (``count_ge - n_ties``)."""
    count_lt: NDArray[np.int64]
    """Permuted < observed, ties excluded (``count_le - n_ties``)."""
    count_abs_ge: NDArray[np.int64]
    """``|permuted| ≥ |observed|``, ties of the absolute values included (so ``-observed`` counts).

    The null is folded at 0, so this is a two-sided count for a null centred at 0,
    which holds approximately for Moran’s I with many cells (its expectation is :math:`-1/(n-1)`).
    For Geary’s C it equals ``count_ge``.
    """
    n_ties: NDArray[np.int64]
    """Permuted values within the tie tolerance of the observed one."""
    mean: NDArray[np.float64]
    """Mean of the permuted values."""
    var: NDArray[np.float64]
    """Population variance of the permuted values."""


@dataclass(frozen=True)
class Autocorr[P: PermStats | None]:
    r"""Moran’s I or Geary’s C per feature, its moments under randomization and, with permutations, its null.

    Constant features, and features with NaN values, get NaN statistics and variances.
    The moments under randomization assume a graph without self-loops: they are NaN if any :math:`w_{ii} \ne 0`.
    """

    statistic: NDArray[np.float64]
    """The statistic per feature."""
    expected: float
    """Its expectation under randomization, :math:`-1 / (n - 1)` for Moran’s I and 1 for Geary’s C."""
    var_rand: NDArray[np.float64]
    """Its variance under randomization per feature (uses each feature’s kurtosis)."""
    perm: P
    """Its permutation null (``None`` without permutations)."""

