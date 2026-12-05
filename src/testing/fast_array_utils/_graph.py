# SPDX-License-Identifier: MPL-2.0
"""Graph statistics on explicit permutations, for tests that pin a specific permutation stream."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from typing import Literal

    import numpy as np
    from numpy.typing import NDArray

    from fast_array_utils.graph import Autocorr, Cross, PermStats
    from fast_array_utils.graph._types import GraphLike, ValuesLike


__all__ = ["autocorr_with_permutations", "cross_with_permutations"]


def autocorr_with_permutations(
    graph: GraphLike, x: ValuesLike, permutations: NDArray[np.integer], /, *, statistic: Literal["morans_i", "gearys_c"]
) -> Autocorr[PermStats | None]:
    """Run :func:`fast_array_utils.graph.morans_i` or :func:`~fast_array_utils.graph.gearys_c` on explicit permutation rows.

    Row p moves cell c to position ``permutations[p, c]``, so each row must be a permutation of the cells;
    they replace ``n_perms`` and ``rng``, and the arithmetic is the public function’s.
    For packages whose tests pin p-values of their own permutation stream.
    """
    from fast_array_utils.graph._autocorr import autocorr_

    if statistic not in {"morans_i", "gearys_c"}:
        msg = f"statistic must be 'morans_i' or 'gearys_c', got {statistic!r}"
        raise ValueError(msg)
    return autocorr_(graph, x, geary=statistic == "gearys_c", n_perms=0, rng=None, explicit=permutations)


def cross_with_permutations(
    graph: GraphLike, x: ValuesLike, y: ValuesLike, permutations: NDArray[np.integer], /, *, analytic: bool = False
) -> Cross[PermStats | None]:
    """Run :func:`fast_array_utils.graph.cross` on explicit permutation rows (see :func:`autocorr_with_permutations`)."""
    from fast_array_utils.graph._autocorr import cross_

    return cross_(graph, x, y, n_perms=0, rng=None, analytic=analytic, explicit=permutations)
