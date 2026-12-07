# SPDX-License-Identifier: MPL-2.0
"""Type categories to be used in type annotations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from . import types


__all__ = ["CpuArray", "DiskArray", "GpuArray", "GraphLike", "RNGLike", "SeedLike", "ValuesLike"]


type SeedLike = int | np.integer | Sequence[int] | np.random.SeedSequence
"""Seeds accepted by :func:`numpy.random.default_rng` (`SPEC 7 <https://scientific-python.org/specs/spec-0007/>`__)."""

type RNGLike = np.random.Generator | np.random.BitGenerator
"""Random number generators accepted by :func:`numpy.random.default_rng` (`SPEC 7 <https://scientific-python.org/specs/spec-0007/>`__)."""


type CpuArray = NDArray[np.generic] | types.CSBase
"""Arrays and matrices stored in CPU memory."""

type GpuArray = types.CupyArray | types.CupyCSMatrix
"""Arrays and matrices stored in GPU memory."""

# TODO(flying-sheep): types.CSDataset  # noqa: TD003
type DiskArray = types.H5Dataset | types.ZarrArray  # type: ignore[type-arg]
"""Arrays and matrices stored on disk."""


type GraphLike = NDArray[np.number] | types.CSBase
"""Cells × cells weights: dense, CSR or CSC."""

type ValuesLike = CpuArray | types.DaskArray
"""Cells × features values: dense, CSR or CSC, or a dask array of those."""
