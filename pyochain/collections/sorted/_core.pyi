# Adapted from python-sortedcontainers (https://github.com/grantjenks/python-sortedcontainers)
# Copyright 2014-2024 Grant Jenks — Licensed under the Apache License 2.0

from abc import ABC
from collections.abc import Callable
from typing import Self, type_check_only

from _typeshed import SupportsRichComparison

from pyochain.abc import DoubleEndedIterator

type KeyFunc[T, OT: SupportsRichComparison] = Callable[[T], OT]

@type_check_only
class SortedCollection[T](ABC):
    """Base class for [`SortedList`][], [`SortedKeyList`][], [`SortedSet`][], [`SortedKeySet`][], [`SortedDict`][] and [`SortedKeyDict`][]."""
    def __contains__(self, value: object, /) -> bool: ...
    def bisect_left(self, value: T) -> int:
        """Return an index to insert `value` in the `SortedCollection`.

        If `value` is already present, the insertion point will be before (to the left of) any existing values.

        Similar to `bisect.bisect_left` in the standard library.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to insert in the `SortedCollection`.

        Returns:
            int: Insertion index of `value` in the `SortedCollection`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl = SortedList([10, 11, 12, 13, 14])
            assert sl.bisect_left(12) == 2

            skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
            assert skl.bisect_left(1) == 4
            ```
        """

    def bisect_right(self, value: T) -> int:
        """Return an index to insert `value` in the `SortedCollection`.

        Similar to [`bisect_left`][], but if `value` is already present, the insertion point will be after (to the right of) any existing values.

        Similar to `bisect.bisect_right` in the standard library.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to insert in the `SortedCollection`.

        Returns:
            int: Insertion index of `value` in the `SortedCollection`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl = SortedList([10, 11, 12, 13, 14])
            assert sl.bisect_right(12) == 3

            skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
            assert skl.bisect_right(1) == 5
            ```
        """
    def index(
        self, value: T, start: int | None = None, stop: int | None = None, /
    ) -> int:
        """Return the first index of `value` in the `SortedCollection`.

        The index must be between `start` and `stop` for `value` to be considered present.

        Negative indices are supported.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to look for.
            start (int | None): Start index. `None` means the beginning of the `SortedCollection`.
            stop (int | None): Stop index. `None` means the end of the `SortedCollection`.

        Returns:
            int: Index of `value`.

        Raises:
            ValueError: If `value` is not present between `start` and `stop`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg
            import pytest

            sl = SortedList("abcde")
            assert sl.index("d") == 3
            with pytest.raises(ValueError):
                sl.index("z")
            skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
            assert skl.index(2) == 3
            with pytest.raises(ValueError):
                skl.index(0)
            ```
        """

    def irange(
        self,
        minimum: T | None = None,
        maximum: T | None = None,
        inclusive: tuple[bool, bool] = (True, True),
    ) -> DoubleEndedIterator[T]:
        """Create a [`DoubleEndedIterator`][] of values between `minimum` and `maximum`.

        Both `minimum` and `maximum` default to `None`, which means the beginning and end of the `SortedCollection`.

        On a [`KeyedCollection`][], `minimum` and `maximum` are values: the key function is applied to them before comparison.

        Args:
            minimum (T | None): Minimum value to start iterating.
            maximum (T | None): Maximum value to stop iterating.
            inclusive (tuple[bool, bool]): Whether `minimum` and `maximum` are included in the range, respectively.

        Returns:
            DoubleEndedIterator[T]: An `Iterator` of values between `minimum` and `maximum`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl = SortedList("abcdefghij")
            it = sl.irange("c", "f")
            assert list(it) == ["c", "d", "e", "f"]

            skl = SortedKeyList(neg, [11, 12, 13, 14, 15])
            it = skl.irange(14.5, 11.5)
            assert list(it) == [14, 13, 12]
            ```
        """
    def islice(
        self, start: int | None = None, stop: int | None = None
    ) -> DoubleEndedIterator[T]:
        """Return a [`DoubleEndedIterator`][] that slices the `SortedCollection` from `start` to `stop`.

        The `start` and `stop` indices are inclusive and exclusive, respectively.

        Both `start` and `stop` default to `None`, which means the beginning and end of the `SortedCollection`.

        Negative indices are supported.

        Args:
            start (int | None): Start index (inclusive).
            stop (int | None): Stop index (exclusive).

        Returns:
            DoubleEndedIterator[T]: An `Iterator` over the values from `start` to `stop`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList("abcdefghij")
            it = sl.islice(2, 6)
            assert list(it) == ["c", "d", "e", "f"]
            ```
        """
    def reset(self, load: int) -> None:
        """Reset the load factor of the `SortedCollection`.

        The default load factor of 1000 works well for collections from tens to tens-of-millions of values.

        Good practice is to use a value that is the cube root of the collection size.

        With billions of elements, the best load factor depends on your usage.

        It's best to leave the load factor at the default until you start benchmarking.

        Runtime complexity: `O(n)`

        Args:
            load (int): Load factor for the sub-vectors of the `SortedCollection`.

        Raises:
            ValueError: If `load` is lower than 1 or greater than 2147483647.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList
            import pytest

            sl = SortedList(range(10))
            sl.reset(2)
            assert sl == list(range(10))
            with pytest.raises(ValueError):
                sl.reset(0)
            ```
        """
    def clear(self) -> None:
        """Remove all values from the `SortedCollection`.

        Runtime complexity: `O(n)`

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList([1, 2, 3])
            sl.clear()
            assert sl.is_empty()
            ```
        """

@type_check_only
class BaseSortedListSet[T](SortedCollection[T], ABC):
    def discard(self, value: T) -> None:
        """Remove `value` from the `SortedCollection` if it is a member.

        If `value` is not a member, do nothing.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to discard from the `SortedCollection`.

        Example:
            ```python
            from pyochain.builtins import Range
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            data = Range(1, 6)

            sl = SortedList(data)
            sl.discard(5)
            sl.discard(0)
            assert sl == [1, 2, 3, 4]

            skl = SortedKeyList(neg, data.rev())
            skl.discard(1)
            skl.discard(0)
            assert skl == [5, 4, 3, 2]
            ```
        """
    def remove(self, value: T, /) -> None:
        """Remove `value` from the `SortedCollection`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to remove from the `SortedCollection`.

        Raises:
            ValueError: If `value` is not a member of a [`BaseSortedList`][].
            KeyError: If `value` is not a member of a [`BaseSortedSet`][].

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg
            import pytest

            data = range(1, 6)

            sl = SortedList(data)
            sl.remove(5)
            assert sl == [1, 2, 3, 4]
            with pytest.raises(ValueError, match="0 not in list"):
                sl.remove(0)

            skl = SortedKeyList(neg, data)
            skl.remove(5)
            assert skl == [4, 3, 2, 1]
            with pytest.raises(ValueError, match="0 not in list"):
                skl.remove(0)
            ```
        """
    def copy(self) -> Self:
        """Return a shallow copy of the `SortedCollection`.

        Runtime complexity: `O(n)`

        Returns:
            Self: A new `SortedCollection` with the same values.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList([3, 1, 2])
            copied = sl.copy()
            copied.append(4)
            assert sl == [1, 2, 3]
            assert copied == [1, 2, 3, 4]
            ```
        """

@type_check_only
class KeyedCollection[T, OT: SupportsRichComparison](SortedCollection[T], ABC):
    """Common interface for [`SortedKeyList`][], [`SortedKeySet`][] and [`SortedKeyDict`][], whose values are sorted based on a key function."""
    def irange_key(
        self,
        min_key: OT | None = None,
        max_key: OT | None = None,
        inclusive: tuple[bool, bool] = (True, True),
    ) -> DoubleEndedIterator[T]:
        """Create a [`DoubleEndedIterator`][] of values between `min_key` and `max_key`.

        Both `min_key` and `max_key` default to `None`, which means the beginning and end of the `SortedCollection`.

        Unlike [`irange`][SortedCollection.irange], `min_key` and `max_key` are **already** keys: the key function is not applied to them.

        Args:
            min_key (OT | None): Minimum key to start iterating.
            max_key (OT | None): Maximum key to stop iterating.
            inclusive (tuple[bool, bool]): Whether `min_key` and `max_key` are included in the range, respectively.

        Returns:
            DoubleEndedIterator[T]: An `Iterator` of values whose keys are between `min_key` and `max_key`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedKeyList
            from operator import neg

            skl = SortedKeyList(neg, [11, 12, 13, 14, 15])
            it = skl.irange_key(-14, -12)
            assert list(it) == [14, 13, 12]
            ```
        """

    def bisect_key_left(self, key: OT) -> int:
        """Return an index to insert a value with key `key` in the `SortedCollection`.

        If `key` is already present, the insertion point will be before (to the left of) any existing keys.

        Similar to `bisect.bisect_left` in the standard library.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            key (OT): Key to look for.

        Returns:
            int: Insertion index of `key`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedKeyList
            from operator import neg

            skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
            assert skl.bisect_key_left(-1) == 4
            ```
        """

    def bisect_key_right(self, key: OT) -> int:
        """Return an index to insert a value with key `key` in the `SortedCollection`.

        Similar to [`bisect_key_left`][], but if `key` is already present, the insertion point will be after (to the right of) any existing keys.

        Similar to `bisect.bisect_right` in the standard library.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            key (OT): Key to look for.

        Returns:
            int: Insertion index of `key`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedKeyList
            from operator import neg

            skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
            assert skl.bisect_key_right(-1) == 5
            ```
        """
