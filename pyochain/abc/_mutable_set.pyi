from abc import abstractmethod
from collections.abc import Iterable, MutableSet
from typing import Any, Self, override

from pyochain.abc import PyoSet

# pyrefly: ignore [implicit-abstract-class]
class PyoMutableSet[T](PyoSet[T], MutableSet[T]):  # pyright: ignore[reportImplicitAbstractClass]
    """Extends [`PyoSet[T]`][PyoSet] and `collections.abc.MutableSet[T]`."""
    # TODO: check logic of typing and impl for vanilla collections.abc
    # Pyo3 forces incompatible implementations of those dunders -> they return `None` instead of `Self`.
    # However, typing-wise, they must return `Self`, otherwise type checkers will complain about unknown return types.
    @override
    # pyrefly: ignore[bad-override]
    def __ior__(self, it: Iterable[T], /) -> Self: ...  # zuban: ignore[override]  # ty: ignore[incompatible-method-override]
    @override
    # pyrefly: ignore[bad-override]
    def __iand__(self, it: Iterable[Any], /) -> Self: ...  # ty: ignore[incompatible-method-override]
    @override
    # pyrefly: ignore[bad-override]
    def __ixor__(self, it: Iterable[T], /) -> Self: ...  # zuban: ignore[override]  # ty: ignore[incompatible-method-override]
    @override
    # pyrefly: ignore[bad-override]
    def __isub__(self, it: Iterable[Any], /) -> Self: ...  # ty: ignore[incompatible-method-override]
    @abstractmethod
    @override
    def add(self, value: T, /) -> None: ...
    @abstractmethod
    @override
    def discard(self, value: T, /) -> None: ...

    # Mixin methods
    @override
    def clear(self) -> None:
        """Remove all elements from this set.

        Example:
            ```python
            s = SetMut(1, 2, 3)
            s.clear()
            assert s.len() == 0
            ```
        """

    @override
    def pop(self) -> T: ...
    @override
    def remove(self, value: T, /) -> None: ...
