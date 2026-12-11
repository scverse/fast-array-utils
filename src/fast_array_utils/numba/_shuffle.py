# SPDX-License-Identifier: MPL-2.0
"""A Fisher-Yates shuffle that draws exactly as :meth:`numpy.random.Generator.shuffle`, callable from numba code.

:mod:`fast_array_utils.numba` imports this module if numba is installed, so numba code can call :func:`~fast_array_utils.numba.shuffle`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numba.core.types as nbtypes
import numpy as np
from numba.extending import overload
from numba.np.random.random_methods import random_interval

from . import shuffle


if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


@numba.njit(cache=True, nogil=True)
def _shuffle(arr: NDArray[np.number], rng: np.random.Generator) -> None:
    if arr.ndim != 1:
        msg = "shuffle takes a 1-D array"
        raise ValueError(msg)
    bits = rng.bit_generator
    for i in range(arr.shape[0] - 1, 0, -1):
        j = np.intp(random_interval(bits, np.uint64(i)))
        arr[i], arr[j] = arr[j], arr[i]


@overload(shuffle, jit_options=dict(nogil=True))
def _overload_shuffle(arr: nbtypes.Array, rng: nbtypes.Type) -> Callable[[nbtypes.Array, nbtypes.Type], None] | None:  # noqa: ARG001
    """Let numba code call :func:`~fast_array_utils.numba.shuffle`, with a :class:`~numpy.random.Generator` as ``rng``."""
    if not isinstance(rng, nbtypes.NumPyRandomGeneratorType):
        return None

    # nopython code:
    def impl(arr: nbtypes.Array, rng: nbtypes.Type) -> None:  # pragma: no cover
        # numba requires `impl`’s annotations to equal `_overload_shuffle`’s, which get numba types, while `impl` gets values
        _shuffle(arr, rng)  # type: ignore[arg-type]

    return impl
