# Adapted from python-sortedcontainers (https://github.com/grantjenks/python-sortedcontainers)
# Copyright 2014-2024 Grant Jenks — Licensed under the Apache License 2.0

from collections.abc import Iterable
from typing import Self, final, override

from _typeshed import SupportsRichComparison

from ._core import KeyedCollection, KeyFunc
from ._list import BaseSortedList

@final
class SortedKeyList[T, OT: SupportsRichComparison](
    BaseSortedList[T], KeyedCollection[T, OT]
):
    """A `MutableSequence` that maintains its values in sorted order based on a key function.

    Values are ordered by the result of the key function applied to each of them.

    The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

    Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedKeyList`.

    Runtime complexity: `O(n*log(n))`

    Example:
        ```python
        from pyochain.collections.sorted import SortedKeyList
        from operator import neg

        skl = SortedKeyList(neg)
        assert repr(skl) == "SortedKeyList(<built-in function neg>, [])"
        skl = SortedKeyList(neg, [3, 1, 2])
        assert repr(skl) == "SortedKeyList(<built-in function neg>, [3, 2, 1])"
        ```
    """
    def __new__(
        cls, key: KeyFunc[T, OT], iterable: Iterable[T] | None = None, /
    ) -> Self:
        """Create a new `SortedKeyList`.

        Args:
            key (KeyFunc[T, OT]): Function used to extract the comparison key.
            iterable (Iterable[T] | None): Initial values.

        Returns:
            Self: A new `SortedKeyList`.
        """

    @override
    def __add__(self, other: Iterable[T]) -> Self: ...
    @override
    def __mul__(self, num: int) -> Self: ...
    @override
    def copy(self) -> Self: ...
