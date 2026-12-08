# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

import re

import numpy as np
from numpy.exceptions import AxisError


def validate_axis(ndim: int, axis: int | None) -> None:
    if axis is None:
        return
    if not isinstance(axis, int | np.integer):  # pragma: no cover
        msg = f"axis must be integer or None, not {axis=!r}."
        raise TypeError(msg)
    if axis == 0 and ndim == 1:
        raise AxisError(axis, ndim, "use axis=None for 1D arrays")
    if axis not in range(ndim):
        raise AxisError(axis, ndim)
    if axis not in (0, 1):  # pragma: no cover
        msg = "We only support axis 0 and 1 at the moment"
        raise NotImplementedError(msg)


BYTE_UNITS = {
    "": 1,
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "tb": 10**12,
    "kib": 2**10,
    "mib": 2**20,
    "gib": 2**30,
    "tib": 2**40,
}
"""Bytes per unit (lower case): SI units are powers of 1000, IEC units powers of 1024, as in :func:`dask.utils.parse_bytes`."""
BYTE_SIZE = re.compile(r"(?P<number>\d+(?:\.\d*)?|\.\d+)\s*(?P<unit>[a-z]*)")
"""A non-negative decimal number and an optional unit."""


def parse_bytes(size: int | str) -> int:
    """Return a size in bytes: an int, or a string of a number and an optional unit such as ``"1.5GB"`` or ``"512 MiB"``."""
    if isinstance(size, bool) or not isinstance(size, int | str):
        msg = f"working_memory must be an int or a str, got {type(size).__name__}"
        raise TypeError(msg)
    if isinstance(size, str):
        match = BYTE_SIZE.fullmatch(size.strip().lower())
        if match is None or match["unit"] not in BYTE_UNITS:
            msg = f"working_memory must be a number of bytes with an optional unit such as '2GiB' or '1.5GB', got {size!r}"
            raise ValueError(msg)
        size = int(float(match["number"]) * BYTE_UNITS[match["unit"]])
    if size < 1:
        msg = f"working_memory must be at least 1 byte, got {size}"
        raise ValueError(msg)
    return size
