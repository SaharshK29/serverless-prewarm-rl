# The one numba entry point this project uses; numba ships no type information.

from collections.abc import Callable

def njit[**P, R](function: Callable[P, R], /) -> Callable[P, R]: ...
