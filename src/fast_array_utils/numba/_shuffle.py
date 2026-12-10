# SPDX-License-Identifier: MPL-2.0
"""A Fisher-Yates shuffle that draws exactly as :meth:`numpy.random.Generator.shuffle`, callable from numba code."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np
from numba.np.random.random_methods import random_interval


if TYPE_CHECKING:
    from numpy.typing import NDArray


__all__ = ["shuffle"]


@numba.njit(cache=True, nogil=True)
def shuffle(rng: np.random.Generator, arr: NDArray[np.number], /) -> None:
    """Shuffle a 1-D array in place, with the same draws and result as ``rng.shuffle(arr)``.

    It's a plain :func:`numba.njit` function, so numba code can call it, e.g. in a :func:`numba.prange` loop
    with one generator per row (``numba.typed.List(rng.spawn(n))``).
    numba's own :meth:`~numpy.random.Generator.shuffle` gives the same result but runs slower on large arrays.
    """
    if arr.ndim != 1:
        msg = "shuffle takes a 1-D array"
        raise ValueError(msg)
    bits = rng.bit_generator
    for i in range(arr.shape[0] - 1, 0, -1):
        j = np.intp(random_interval(bits, np.uint64(i)))
        arr[i], arr[j] = arr[j], arr[i]
