# SPDX-License-Identifier: MPL-2.0
r"""Numba utilities, mainly used to deal with :ref:`numba-threading-layer` of :doc:`numba <numba:index>`.

``numba.config.THREADING_LAYER`` : env variable :envvar:`NUMBA_THREADING_LAYER`
    This can be set to a :class:`ThreadingLayer` or :class:`TheadingCategory`.
``numba.config.THREADING_LAYER_PRIORITY`` : env variable :envvar:`NUMBA_THREADING_LAYER_PRIORITY`
    This can be set to a list of :class:`ThreadingLayer`\ s.

``fast-array-utils`` provides the following utilities:
"""

from __future__ import annotations

import os
import sys
import warnings
from contextlib import suppress
from functools import update_wrapper, wraps
from types import FunctionType
from typing import TYPE_CHECKING, Literal, cast, overload


if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from numpy.typing import NDArray

    from ..typing import RNGLike, SeedLike


__all__ = ["TheadingCategory", "ThreadingLayer", "njit", "shuffle"]


type TheadingCategory = Literal["default", "safe", "threadsafe", "forksafe"]
"""Identifier for a threading layer category."""
type ThreadingLayer = Literal["tbb", "omp", "workqueue"]
"""Identifier for a concrete threading layer."""


LAYERS: dict[TheadingCategory, set[ThreadingLayer]] = {
    "default": {"tbb", "omp", "workqueue"},
    "safe": {"tbb"},
    "threadsafe": {"tbb", "omp"},
    "forksafe": {"tbb", "workqueue", *(() if sys.platform == "linux" else {"omp"})},
}


def _is_on_worker_thread() -> bool:
    import threading

    # Callers in thread pools (e.g. dask’s threaded scheduler) already parallelize,
    # and parallel kernels in each thread would oversubscribe (omp gives every caller its own team).
    return threading.current_thread() is not threading.main_thread()


_inherited_layer: ThreadingLayer | None = None


def _after_fork_in_child() -> None:
    global _inherited_layer  # noqa: PLW0603
    try:
        _inherited_layer = None if (numba := sys.modules.get("numba")) is None else numba.threading_layer()
    except ValueError:  # no parallel code ran before the fork
        _inherited_layer = None


if hasattr(os, "register_at_fork"):  # Unix only; only sees `os.fork`, and only if this module was imported before
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _is_in_unsafe_fork() -> bool:
    # e.g. GNU OpenMP terminates forked children
    return _inherited_layer is not None and _inherited_layer not in LAYERS["forksafe"]


@overload
def njit[**P, R](fn: Callable[P, R], /, *, nogil: bool = True) -> Callable[P, R]: ...
@overload
def njit[**P, R](*, nogil: bool = True) -> Callable[[Callable[P, R]], Callable[P, R]]: ...
def njit[**P, R](fn: Callable[P, R] | None = None, /, *, nogil: bool = True) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Jit-compile a function using numba.

    On call, this function dispatches to a parallel or serial numba function,
    depending on the current threading environment.
    When called from a thread other than the main thread (e.g. a dask worker or thread pool),
    it runs the serial function, since the caller is assumed to parallelize already.
    In a process forked after numba launched a threading layer that isn’t fork-safe
    (GNU OpenMP on Linux), it runs the serial function.
    TBB is only fork-safe when forked from the thread that launched it, which isn’t detected.

    Parameters
    ----------
    nogil
        Release the GIL while the compiled function runs (see :func:`numba.jit`).
    """
    # See https://github.com/numbagg/numbagg/pull/201/files#r1409374809

    def decorator(f: Callable[P, R], /) -> Callable[P, R]:
        import numba

        from ._parallel_runtime import _needs_parallel_runtime_probe, _parallel_numba_runtime_layer

        assert isinstance(f, FunctionType)

        # use distinct names so numba doesn’t reuse the wrong version’s cache
        fns: dict[bool, Callable[P, R]] = {
            parallel: numba.njit(
                _copy_function(f, __qualname__=f"{f.__qualname__}-{'parallel' if parallel else 'serial'}"), cache=True, parallel=parallel, nogil=nogil
            )
            for parallel in (True, False)
        }

        @wraps(f)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            msg = None
            if _is_on_worker_thread():
                return fns[False](*args, **kwargs)
            if _is_in_unsafe_fork():
                msg = (
                    f"Detected a fork after numba launched the {_inherited_layer} threading layer, which isn’t fork-safe here. "
                    f"Running {f.__name__} in serial mode. To avoid this fallback, use the `spawn` or `forkserver` start method, "
                    "or if you can’t control how the process is forked, set `NUMBA_THREADING_LAYER=forksafe` before running parallel code."
                )
            elif _needs_parallel_runtime_probe() and _parallel_numba_runtime_layer() is None:
                msg = (
                    f"Detected an unsupported numba parallel runtime. Running {f.__name__} in serial mode as a workaround. "
                    "Set `NUMBA_THREADING_LAYER=workqueue` or install `tbb` to avoid this fallback."
                )
            if not (run_parallel := msg is None):
                warnings.warn(msg, UserWarning, stacklevel=2)
            return fns[run_parallel](*args, **kwargs)

        return wrapper

    return decorator if fn is None else decorator(fn)


def _copy_function[F: FunctionType](f: F, **overrides: object) -> F:
    new = FunctionType(code=f.__code__, globals=f.__globals__, name=f.__name__, argdefs=f.__defaults__, closure=f.__closure__)
    new.__kwdefaults__ = f.__kwdefaults__
    new = cast("F", update_wrapper(new, f))
    for key, value in overrides.items():
        setattr(new, key, value)
    return new


def shuffle(arr: NDArray[np.number], /, *, rng: RNGLike | SeedLike | None = None) -> None:
    """Shuffle a 1-D array in place, with the same draws and result as ``np.random.default_rng(rng).shuffle(arr)``.

    numba code can call it too, with a :class:`~numpy.random.Generator` as ``rng``,
    e.g. in a ``numba.prange`` loop with one generator per row (``numba.typed.List(rng.spawn(n))``).
    numba’s own :meth:`~numpy.random.Generator.shuffle` gives the same result but runs slower on large arrays.

    Parameters
    ----------
    arr
        The 1-D array to shuffle.
    rng
        Seed or generator for the random draws, passed to :func:`numpy.random.default_rng`.
    """
    import numpy as np

    from ._shuffle import _shuffle

    _shuffle(arr, np.random.default_rng(rng))


with suppress(ImportError):  # registers the overload that lets numba code call `shuffle`
    from . import _shuffle  # noqa: F401
