"""Array types for compiled kernels.

numpy types the elements of an `NDArray` as Any, which would spread through
every kernel. These protocols describe the same arrays with typed elements.
"""

from typing import Protocol


class Vector[T](Protocol):
    """A one-dimensional array with elements of type T."""

    def __len__(self) -> int:
        """Return the number of elements."""
        ...

    def __getitem__(self, index: int, /) -> T:
        """Read one element."""
        ...

    def __setitem__(self, index: int, value: T, /) -> None:
        """Write one element."""
        ...

    def fill(self, value: T, /) -> None:
        """Set every element."""
        ...


type IntVector = Vector[int]
type FloatVector = Vector[float]


class Matrix[T](Protocol):
    """A two-dimensional array with elements of type T."""

    def __getitem__(self, index: tuple[int, int], /) -> T:
        """Read one element."""
        ...

    def __setitem__(self, index: tuple[int, int], value: T, /) -> None:
        """Write one element."""
        ...


type FloatMatrix = Matrix[float]
