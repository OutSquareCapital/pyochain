# Adapted from python-sortedcontainers (https://github.com/grantjenks/python-sortedcontainers)
# Copyright 2014-2024 Grant Jenks — Licensed under the Apache License 2.0

from collections.abc import Iterable
from typing import Self, final, override

from pyochain._types import SupportsHashableAndRichComparison

from ._core import KeyedCollection, KeyFunc
from ._set import BaseSortedSet

type SetKeyFunc[T, OT: SupportsHashableAndRichComparison] = KeyFunc[T, OT]

@final
class SortedKeySet[T, OT: SupportsHashableAndRichComparison](
    BaseSortedSet[T], KeyedCollection[T, OT]
):
    """A `MutableSet` whose values are maintained in sorted order based on a key function."""
    def __new__(
        cls, key: SetKeyFunc[T, OT], iterable: Iterable[T] | None = None, /
    ) -> Self:
        """Create a new `SortedKeySet`, whose values are ordered by a key function.

        The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

        Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedKeySet`.

        Runtime complexity: `O(n*log(n))`

        Args:
            key (SetKeyFunc[T, OT]): Function used to extract the comparison key.
            iterable (Iterable[T] | None): Initial values.

        Returns:
            Self: A new `SortedKeySet`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedKeySet
            from operator import neg

            ss = SortedKeySet(neg, [3, 1, 2, 5, 4])
            assert repr(ss) == "SortedKeySet(<built-in function neg>, [5, 4, 3, 2, 1])"
            ```
        """
    # NOTE: `BaseSortedSet` accepts any orderable type in these methods, but here the key function only handles `T`.
    # The overrides are thus stricter on purpose, hence the ignores.
    @override
    # pyrefly: ignore[bad-override]
    def __xor__(self, other: Iterable[T]) -> SortedKeySet[T, OT]: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def __rxor__(self, other: Iterable[T]) -> SortedKeySet[T, OT]: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def __or__(self, other: Iterable[T]) -> SortedKeySet[T, OT]: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def __ror__(self, other: Iterable[T]) -> SortedKeySet[T, OT]: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
    @override
    def __rand__[O](self, other: Iterable[O]) -> SortedKeySet[O, OT]: ...
    @override
    # pyrefly: ignore[bad-override]
    def __rsub__(self, other: Iterable[T]) -> SortedKeySet[T, OT]: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def union(self, other: Iterable[T], /) -> SortedKeySet[T, OT]: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def symmetric_difference(self, other: Iterable[T], /) -> SortedKeySet[T, OT]: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
