# The numba entry points this project uses; numba ships no type information.

from collections.abc import Callable
from typing import overload

@overload
def njit[**P, R](function: Callable[P, R], /) -> Callable[P, R]: ...
@overload
def njit[**P, R](*, parallel: bool) -> Callable[[Callable[P, R]], Callable[P, R]]: ...
def prange(stop: int, /) -> range: ...
