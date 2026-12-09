# SPDX-License-Identifier: MPL-2.0
"""The analytic moments of Moran’s I and Geary’s C under randomization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._graph import Graph


__all__ = ["analytic_moments"]


def analytic_moments(graph: Graph, m2: NDArray[np.float64], m4: NDArray[np.float64], *, geary: bool) -> tuple[float, NDArray[np.float64]]:
    """Return the expectation and the variance under randomization of Moran’s I, or with ``geary`` of Geary’s C.

    The randomization moments of Cliff and Ord (1981), with each feature’s kurtosis b2 (as esda’s ``VI_rand`` and ``VC_rand``).
    They assume :math:`w_{ii} = 0`, so a graph with self-loops gets NaN.
    """
    if graph.diag.any():
        return np.nan, np.full_like(m2, np.nan)
    n = np.float64(graph.degree.shape[0])  # numpy division: n < 4 gives inf/nan, not ZeroDivisionError
    s0, s1, s2 = graph.s0, graph.s1, graph.s2
    with np.errstate(divide="ignore", invalid="ignore"):
        b2 = n * m4 / m2**2
        if geary:
            vc_num = (
                (n - 1) * s1 * (n * n - 3 * n + 3 - (n - 1) * b2)
                - 0.25 * (n - 1) * s2 * (n * n + 3 * n - 6 - (n * n - n + 2) * b2)
                + s0**2 * (n * n - 3 - (n - 1) ** 2 * b2)
            )
            return 1.0, vc_num / (n * (n - 2) * (n - 3) * s0**2)
        ei = -1.0 / (n - 1)
        vi_num = n * ((n * n - 3 * n + 3) * s1 - n * s2 + 3 * s0**2) - b2 * ((n * n - n) * s1 - 2 * n * s2 + 6 * s0**2)
        return float(ei), vi_num / ((n - 1) * (n - 2) * (n - 3) * s0**2) - ei**2
