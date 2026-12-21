# Adapted from python-sortedcontainers (https://github.com/grantjenks/python-sortedcontainers)
# Copyright 2014-2024 Grant Jenks — Licensed under the Apache License 2.0

from abc import ABC, abstractmethod
from collections.abc import Iterable
from types import NotImplementedType
from typing import Never, Self, final, overload, override, type_check_only

from _typeshed import SupportsRichComparison

from pyochain.abc import PyoIterator, PyoMutableSequence
from pyochain.builtins import Vec

from ._core import BaseSortedListSet

@type_check_only
class BaseSortedList[T](BaseSortedListSet[T], PyoMutableSequence[T], ABC):
    @abstractmethod
    def __add__(self, other: Iterable[T]) -> Self:
        """Return a new `BaseSortedList` containing the values of both `self` and `other`.

        Values in `other` do not need to be in sorted order.

        Runtime complexity: `O(n*log(n))`

        Args:
            other (Iterable[T]): Values to add.

        Returns:
            Self: A new `BaseSortedList`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl1 = SortedList("bat")
            sl2 = SortedList("cat")
            added = sl1 + sl2
            assert added == SortedList(["a", "a", "b", "c", "t", "t"])

            skl1 = SortedKeyList(neg, [5, 4, 3])
            skl2 = SortedKeyList(neg, [2, 1, 0])
            new = skl1 + skl2
            assert new == [5, 4, 3, 2, 1, 0]
            ```
        """

    @abstractmethod
    def __mul__(self, num: int) -> Self:
        """Return a new `BaseSortedList` with `num` shallow copies of each value.

        Runtime complexity: `O(n*log(n))`

        Args:
            num (int): Count of shallow copies.

        Returns:
            Self: A new `BaseSortedList`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl = SortedList("abc")
            new = sl * 3
            assert new == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])

            skl = SortedKeyList(neg, [3, 2, 1])
            new = skl * 2
            assert new == [3, 3, 2, 2, 1, 1]
            ```
        """

    @override
    def __iter__(self) -> PyoIterator[T]:
        """Return an `Iterator` over the `BaseSortedList`.

        Adding or deleting values while iterating may skip or repeat values.
        """

    @override
    def __contains__(self, value: object) -> bool:
        """Return `True` if `value` is an element of the `BaseSortedList`.

        Runtime complexity: `O(log(n))`

        Args:
            value (object): Value to search for.

        Returns:
            bool: `True` if `value` is in the `BaseSortedList`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl = SortedList([1, 2, 3, 4, 5])
            assert 3 in sl

            skl = SortedKeyList(neg, [1, 2, 3, 4, 5])
            assert 3 in skl
            ```
        """

    @override
    def __eq__(self, other: object) -> bool:
        """Return `True` if and only if the `BaseSortedList` is equal to `other`.

        Comparisons use lexicographical order, as with any `Sequence`.

        If `other` is not a `Sequence`, return `NotImplemented`.

        Runtime complexity: `O(n)`

        Args:
            other (object): `Sequence` to compare with.

        Returns:
            bool: `True` if the `BaseSortedList` is equal to `other`.

        Example:
            ```python
            from pyochain.builtins import Vec
            from pyochain.collections.sorted import SortedList, SortedSet

            sl = SortedList([3, 1, 2])
            assert sl == [1, 2, 3]
            assert sl == (1, 2, 3)
            assert sl == range(1, 4)
            assert sl == Vec(1, 2, 3)
            assert sl == SortedList([1, 2, 3])
            assert sl == SortedSet([1, 2, 3])
            assert not sl == {1, 2, 3}
            ```
        """

    @override
    def __ne__(self, other: object) -> bool:
        """Return `True` if and only if the `BaseSortedList` is not equal to `other`.

        Comparisons use lexicographical order, as with any `Sequence`.

        If `other` is not a `Sequence`, return `NotImplemented`.

        Runtime complexity: `O(n)`

        Args:
            other (object): `Sequence` to compare with.

        Returns:
            bool: `True` if the `BaseSortedList` is not equal to `other`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList([3, 1, 2])
            assert sl != [1, 2]
            assert sl != (1, 2, 4)
            assert sl != {1, 2, 3}
            ```
        """

    def __lt__(self, other: object) -> NotImplementedType | bool:
        """Return `True` if and only if the `BaseSortedList` is less than `other`.

        Comparisons use lexicographical order, as with any `Sequence`.

        Runtime complexity: `O(n)`

        Args:
            other (object): `Sequence` to compare with.

        Returns:
            NotImplementedType | bool: `True` if the `BaseSortedList` is less than `other`, `NotImplemented` if `other` is not a `Sequence`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeySet
            import pytest

            sl = SortedList([1, 2, 3])
            assert sl < [1, 2, 4]
            assert sl < (1, 2, 3, 0)
            assert sl < SortedKeySet(abs, [1, 2, 4])
            assert not sl < [1, 2, 3]
            with pytest.raises(TypeError):
                sl < {1, 2, 3}
            ```
        """

    def __gt__(self, other: object) -> NotImplementedType | bool:
        """Return `True` if and only if the `BaseSortedList` is greater than `other`.

        Comparisons use lexicographical order, as with any `Sequence`.

        Runtime complexity: `O(n)`

        Args:
            other (object): `Sequence` to compare with.

        Returns:
            NotImplementedType | bool: `True` if the `BaseSortedList` is greater than `other`, `NotImplemented` if `other` is not a `Sequence`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList([1, 2, 3])
            assert sl > [1, 2, 2, 9]
            assert sl > (1, 2)
            assert not sl > [1, 2, 3]
            ```
        """

    def __le__(self, other: object) -> NotImplementedType | bool:
        """Return `True` if and only if the `BaseSortedList` is less than or equal to `other`.

        Comparisons use lexicographical order, as with any `Sequence`.

        Runtime complexity: `O(n)`

        Args:
            other (object): `Sequence` to compare with.

        Returns:
            NotImplementedType | bool: `True` if the `BaseSortedList` is less than or equal to `other`, `NotImplemented` if `other` is not a `Sequence`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList([1, 2, 3])
            assert sl <= [1, 2, 3]
            assert sl <= (1, 3)
            assert not sl <= [1, 2]
            ```
        """

    def __ge__(self, other: object) -> NotImplementedType | bool:
        """Return `True` if and only if the `BaseSortedList` is greater than or equal to `other`.

        Comparisons use lexicographical order, as with any `Sequence`.

        Runtime complexity: `O(n)`

        Args:
            other (object): `Sequence` to compare with.

        Returns:
            NotImplementedType | bool: `True` if the `BaseSortedList` is greater than or equal to `other`, `NotImplemented` if `other` is not a `Sequence`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList([1, 2, 3])
            assert sl >= [1, 2, 3]
            assert sl >= (1, 2)
            assert not sl >= [1, 3]
            ```
        """

    @override
    def __delitem__(self, index: int | slice) -> None:
        """Remove the value at `index` from the `BaseSortedList`.

        Supports `slice`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int | slice): `int` or `slice` for indexing.

        Raises:
            IndexError: If `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList("abcde")

            del sl[2]
            assert sl == ["a", "b", "d", "e"]

            del sl[:2]
            assert sl == ["d", "e"]
            ```
        """

    @override
    def __len__(self) -> int:
        """Return the size of the `BaseSortedList`.

        Returns:
            int: Size of the `BaseSortedList`.
        """

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice) -> Vec[T]: ...
    @override
    def __getitem__(self, index: int | slice) -> T | Vec[T]:
        """Return the value at `index` in the `BaseSortedList`.

        Supports `slice`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int | slice): `int` or `slice` for indexing.

        Returns:
            T | Vec[T]: The value, or a [`Vec`][] of values for a `slice`.

        Raises:
            IndexError: If `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList
            from pyochain.builtins import Vec

            sl = SortedList("abcde")

            assert sl[1] == "b"
            assert sl[-1] == "e"
            assert sl[2:5] == Vec("c", "d", "e")
            ```
        """

    @override
    def __iadd__(self, other: Iterable[T]) -> Self:
        """Add the values from `other` to the `BaseSortedList`, in place.

        Values in `other` do not need to be in sorted order.

        Runtime complexity: `O(k*log(n))` -- approximate.

        Args:
            other (Iterable[T]): Values to add.

        Returns:
            Self: The same `BaseSortedList`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList("bat")
            sl += "cat"
            assert sl == SortedList(["a", "a", "b", "c", "t", "t"])
            ```
        """

    def __imul__(self, num: int) -> Self:
        """Replace the values of the `BaseSortedList` with `num` shallow copies of each value, in place.

        Runtime complexity: `O(n*log(n))`

        Args:
            num (int): Count of shallow copies.

        Returns:
            Self: The same `BaseSortedList`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList("abc")
            sl *= 3
            assert sl == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])
            ```
        """

    def __radd__(self, other: Iterable[T]) -> Self: ...
    def __rmul__(self, num: int) -> Self: ...
    @override
    def __reversed__(self) -> PyoIterator[T]:
        """Return a reverse `Iterator` over the `BaseSortedList`.

        Adding or deleting values while iterating may skip or repeat values.
        """

    @overload
    def __setitem__(self, index: int, value: T) -> None: ...
    @overload
    def __setitem__(self, index: slice, value: Iterable[T]) -> Never: ...
    @override
    def __setitem__(self, index: int | slice, value: T | Iterable[T]) -> None:
        """Delete the value at `index` and add `value` to the `BaseSortedList`.

        Unlike most `MutableSequence` implementations, there's no guarantee that `sl[index] == value` after this operation.

        Warning:
            `slice` assignment is not supported and raises a `TypeError`.

        Args:
            index (int | slice): Index of the value to replace.
            value (T | Iterable[T]): Value to add.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList("abcde")

            sl[2] = "f"
            assert sl == SortedList(["a", "b", "d", "e", "f"])
            ```
        """
    @override
    def append(self, value: T) -> None:
        """Add `value` to the `BaseSortedList`.

        Runtime complexity: `O(log(n))` -- approximate.

        Warning:
            Unlike `list.append`, this method does not add the value to the end of the `BaseSortedList`.

            The value is added in sorted order.

        Args:
            value (T): Value to add.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl = SortedList()
            sl.append(3)
            sl.append(1)
            sl.append(2)
            assert sl == [1, 2, 3]

            skl = SortedKeyList(neg)
            skl.append(3)
            skl.append(1)
            skl.append(2)
            assert skl == [3, 2, 1]
            ```
        """
    @override
    def count(self, value: T) -> int:
        """Return the number of occurrences of `value` in the `BaseSortedList`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to count.

        Returns:
            int: Number of occurrences of `value`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl = SortedList([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
            assert sl.count(3) == 3

            skl = SortedKeyList(neg, [4, 4, 4, 4, 3, 3, 3, 2, 2, 1])
            assert skl.count(2) == 2
            ```
        """

    @override
    def clear(self) -> None: ...
    @override
    def insert(self, index: int, value: T) -> None:
        """Add `value` to the `BaseSortedList`. Prefer [`append`][] instead.

        Warning:
            Unlike `list.insert`, this method does not add the value at the specified index, the latter is ignored.

            The value is added in sorted order.

        Args:
            index (int): Ignored, only here for compatibility with the `MutableSequence` protocol.
            value (T): Value to add.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList([1, 2, 3])
            sl.insert(0, 4)
            assert sl == [1, 2, 3, 4]
            ```
        """

    @override
    def pop(self, index: int = -1) -> T:
        """Remove and return the value at `index` in the `BaseSortedList`.

        Negative indices are supported.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int): Index of the value.

        Returns:
            T: Value at `index`.

        Raises:
            IndexError: If the `BaseSortedList` is empty or `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList

            sl = SortedList("abcde")
            assert sl.pop() == "e"
            assert sl.pop(2) == "c"
            assert sl == SortedList(["a", "b", "d"])
            ```
        """
    @override
    def extend(self, iterable: Iterable[T]) -> None:
        """Add all the values from `iterable` to the `BaseSortedList`.

        Runtime complexity: `O(k*log(n))` -- approximate.

        Warning:
            Unlike `list.extend`, this method does not add the values to the end of the `BaseSortedList`.

            The values are added in sorted order.

        Args:
            iterable (Iterable[T]): Values to add.

        Example:
            ```python
            from pyochain.collections.sorted import SortedList, SortedKeyList
            from operator import neg

            sl = SortedList()
            sl.extend([3, 1, 2])
            assert sl == SortedList([1, 2, 3])

            skl = SortedKeyList(neg)
            skl.extend([3, 1, 2])
            assert skl == [3, 2, 1]
            ```
        """

    @override
    def reverse(self) -> None:
        """Not supported: a `BaseSortedList` maintains its values in sorted order, they may not be reversed in place.

        Use `sl.rev()` or `reversed(sl)` for an `Iterator` over values in descending order.

        Implemented to override `MutableSequence.reverse`, which provides an erroneous default implementation.

        Raises:
            NotImplementedError: Always.

        Example:
            ```python
            from pyochain.builtins import Seq
            from pyochain.collections.sorted import SortedList
            import pytest

            sl = SortedList([1, 2, 3])
            with pytest.raises(NotImplementedError):
                sl.reverse()
            assert sl.rev().collect(Seq) == (3, 2, 1)
            ```
        """

@final
class SortedList[T: SupportsRichComparison](BaseSortedList[T]):
    """A `MutableSequence` that maintains its values in sorted order.

    Values must be comparable.

    The total ordering of values must not change while they are stored in the `SortedList`.

    A `SortedList` uses lexicographical ordering semantics when compared to any other `Sequence`.

    Some methods of `MutableSequence` are not supported: `reverse` and `slice` assignment.

    Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedList`.

    Runtime complexity: `O(n*log(n))`

    Example:
        ```python
        from pyochain.collections.sorted import SortedList

        sl = SortedList()
        assert repr(sl) == "SortedList([])"
        sl = SortedList([3, 1, 2, 5, 4])
        assert repr(sl) == "SortedList([1, 2, 3, 4, 5])"
        ```
    """

    def __new__(cls, iterable: Iterable[T] | None = None) -> Self: ...
    def __copy__(self) -> Self: ...
    @override
    def __add__(self, other: Iterable[T]) -> Self: ...
    @override
    def __mul__(self, num: int) -> Self: ...
    @override
    def copy(self) -> Self: ...
