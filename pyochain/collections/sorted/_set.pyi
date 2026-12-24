# Adapted from python-sortedcontainers (https://github.com/grantjenks/python-sortedcontainers)
# Copyright 2014-2024 Grant Jenks — Licensed under the Apache License 2.0

from abc import ABC
from collections.abc import Iterable
from typing import Any, Self, final, overload, override, type_check_only

from pyochain._types import SupportsHashableAndRichComparison
from pyochain.abc import PyoIterator, PyoMutableSet, PyoSequence
from pyochain.builtins import Vec

from ._core import BaseSortedListSet

@type_check_only
class BaseSortedSet[T](PyoMutableSet[T], PyoSequence[T], BaseSortedListSet[T], ABC):
    @override
    def __contains__(self, value: object) -> bool:
        """Return `True` if `value` is an element of the `BaseSortedSet`.

        Runtime complexity: `O(1)`

        Args:
            value (object): Value to search for.

        Returns:
            bool: `True` if `value` is in the `BaseSortedSet`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            assert 3 in ss
            assert not 6 in ss
            ```
        """

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice) -> Vec[T]: ...
    @override
    def __getitem__(self, index: int | slice) -> T | Vec[T]:
        """Return the value at `index` in the `BaseSortedSet`.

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
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet("abcde")
            assert ss[2] == "c"
            assert ss[-1] == "e"
            assert ss[2:5] == Vec("c", "d", "e")
            ```
        """

    def __delitem__(self, index: int | slice) -> None:
        """Remove the value at `index` from the `BaseSortedSet`.

        Supports `slice`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int | slice): `int` or `slice` for indexing.

        Raises:
            IndexError: If `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet
            import pytest

            ss = SortedSet("abcde")
            del ss[2]
            assert ss == SortedSet(["a", "b", "d", "e"])
            del ss[:2]
            assert ss == SortedSet(["d", "e"])
            with pytest.raises(IndexError):
                del ss[10]
            ```
        """

    @override
    def __len__(self) -> int:
        """Return the size of the `BaseSortedSet`.

        Returns:
            int: Size of the `BaseSortedSet`.
        """

    @override
    def __iter__(self) -> PyoIterator[T]:
        """Return an `Iterator` over the `BaseSortedSet`.

        Adding or deleting values from the `BaseSortedSet` while iterating may skip or repeat values.
        """

    @override
    def __reversed__(self) -> PyoIterator[T]:
        """Return a reverse `Iterator` over the `BaseSortedSet`.

        Adding or deleting values while iterating the `BaseSortedSet` may skip or repeat values.
        """

    def __copy__(self) -> Self: ...
    @override
    def __sub__(self, other: Iterable[Any]) -> Self: ...
    @override
    # pyrefly: ignore [bad-override]
    def __rsub__[O: SupportsHashableAndRichComparison](  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> BaseSortedSet[O]: ...
    @override
    def __and__(self, other: Iterable[Any]) -> Self: ...
    @override
    # pyrefly: ignore [bad-override]
    def __rand__[O: SupportsHashableAndRichComparison](  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> BaseSortedSet[O]: ...
    @override
    # pyrefly: ignore [bad-override]
    def __xor__[O: SupportsHashableAndRichComparison](  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> BaseSortedSet[T | O]: ...
    @override
    # pyrefly: ignore [bad-override]
    def __rxor__[O: SupportsHashableAndRichComparison](  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> BaseSortedSet[T | O]: ...
    @override
    # pyrefly: ignore [bad-override]
    def __or__[O: SupportsHashableAndRichComparison](  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> BaseSortedSet[T | O]: ...
    @override
    # pyrefly: ignore [bad-override]
    def __ror__[O: SupportsHashableAndRichComparison](  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> BaseSortedSet[T | O]: ...
    @override
    # pyrefly: ignore [bad-override]
    def union[O: SupportsHashableAndRichComparison](  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
        self, other: Iterable[O], /
    ) -> BaseSortedSet[T | O]:
        """Return a new `BaseSortedSet` with the values of both `self` and `iterable`.

        Args:
            other (Iterable[O]): Values to add.

        Returns:
            BaseSortedSet[T | O]: A new `BaseSortedSet`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            assert ss.union([4, 5, 6, 7]) == SortedSet([1, 2, 3, 4, 5, 6, 7])
            ```

        """
    @override
    def index(
        self, value: T, start: int | None = None, stop: int | None = None, /
    ) -> int: ...
    @override
    def is_subset(self, other: Iterable[object], /) -> bool: ...
    @override
    def is_superset(self, other: Iterable[object], /) -> bool: ...
    @override
    def add(self, value: T) -> None:
        """Add `value` to the `BaseSortedSet`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to add.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet()
            ss.add(3)
            ss.add(1)
            ss.add(2)
            ss.add(2)
            assert ss == SortedSet([1, 2, 3])
            ```
        """

    @override
    def clear(self) -> None:
        """Remove all values from the `BaseSortedSet`.

        Runtime complexity: `O(n)`

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3])
            ss.clear()
            assert ss.is_empty()
            ```
        """

    @override
    def copy(self) -> Self:
        """Return a shallow copy of the `BaseSortedSet`.

        Runtime complexity: `O(n)`

        Returns:
            Self: A new `BaseSortedSet` with the same values.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([3, 1, 2])
            copied = ss.copy()
            copied.add(4)
            assert ss == SortedSet([1, 2, 3])
            assert copied == SortedSet([1, 2, 3, 4])
            ```
        """

    @override
    def count(self, value: T) -> int:
        """Return the number of occurrences of `value` in the `BaseSortedSet`.

        Since by definition, a `BaseSortedSet` contains no duplicate values, this method returns either 0 or 1.

        Runtime complexity: `O(1)`

        Args:
            value (T): Value to count.

        Returns:
            int: Number of occurrences of `value`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            assert ss.count(3) == 1
            assert ss.count(6) == 0
            ```
        """

    @override
    def discard(self, value: T) -> None:
        """Remove `value` from the `BaseSortedSet` if it is a member.

        If `value` is not a member, do nothing.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to discard.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            ss.discard(5)
            ss.discard(0)
            assert ss == set([1, 2, 3, 4])
            ```
        """

    @override
    def pop(self, index: int = -1) -> T:
        """Remove and return the value at `index` in the `BaseSortedSet`.

        Negative indices are supported.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int): Index of the value.

        Returns:
            T: Value at `index`.

        Raises:
            IndexError: If the `BaseSortedSet` is empty or `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet("abcde")
            assert ss.pop() == "e"
            assert ss.pop(2) == "c"
            assert ss == SortedSet(["a", "b", "d"])
            ```
        """

    @override
    def remove(self, value: T) -> None:
        """Remove `value` from the `BaseSortedSet`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            value (T): Value to remove.

        Raises:
            KeyError: If `value` is not a member.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet
            import pytest

            ss = SortedSet([1, 2, 3, 4, 5])
            ss.remove(5)
            assert ss == set([1, 2, 3, 4])
            with pytest.raises(KeyError):
                ss.remove(0)
            ```
        """

    @override
    def difference(self, other: Iterable[Any], /) -> Self:
        """Return the values that are in the `BaseSortedSet` but not in `other`, as a new `BaseSortedSet`.

        Args:
            other (Iterable[Any]): Values to remove.

        Returns:
            Self: A new `BaseSortedSet`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            assert ss.difference([4, 5, 6, 7]) == SortedSet([1, 2, 3])
            ```

        """

    def difference_update(self, other: Iterable[T], /) -> None:
        """Remove all values of `other` from the `BaseSortedSet`, in place.

        Args:
            other (Iterable[T]): Values to remove.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            ss.difference_update([4, 5, 6, 7])
            assert ss == SortedSet([1, 2, 3])
            ```
        """

    @override
    def intersection(self, other: Iterable[Any], /) -> Self:
        """Return the values that are both in the `BaseSortedSet` and in `other`, as a new `BaseSortedSet`.

        Args:
            other (Iterable[Any]): Values to intersect with.

        Returns:
            Self: A new `BaseSortedSet`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            assert ss.intersection([4, 5, 6, 7]) == SortedSet([4, 5])
            ```

        """

    def intersection_update(self, other: Iterable[Any], /) -> None:
        """Keep only the values that are also in `other`, in place.

        Args:
            other (Iterable[Any]): Values to intersect with.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            ss.intersection_update([4, 5, 6, 7])
            assert ss == SortedSet([4, 5])
            ```
        """

    @override
    # pyrefly: ignore [bad-override]
    def symmetric_difference[O: SupportsHashableAndRichComparison](  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[override]
        self, other: Iterable[O], /
    ) -> BaseSortedSet[T | O]:
        """Return the values that are in exactly one of the `BaseSortedSet` and `other`, as a new `BaseSortedSet`.

        Args:
            other (Iterable[O]): Values to compare with.

        Returns:
            BaseSortedSet[T | O]: A new `BaseSortedSet`.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            assert ss.symmetric_difference([4, 5, 6, 7]) == SortedSet([1, 2, 3, 6, 7])
            ```
        """

    def symmetric_difference_update(self, other: Iterable[T], /) -> None:
        """Keep only the values that are in exactly one of the `BaseSortedSet` and `other`, in place.

        Args:
            other (Iterable[T]): Values to compare with.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            ss.symmetric_difference_update([4, 5, 6, 7])
            assert ss == SortedSet([1, 2, 3, 6, 7])
            ```
        """

    def update(self, iterable: Iterable[T], /) -> None:
        """Add the values from `iterable` to the `BaseSortedSet`, in place.

        Args:
            iterable (Iterable[T]): Values to add.

        Example:
            ```python
            from pyochain.collections.sorted import SortedSet

            ss = SortedSet([1, 2, 3, 4, 5])
            ss.update([4, 5, 6, 7])
            assert ss == SortedSet([1, 2, 3, 4, 5, 6, 7])
            ```
        """

@final
class SortedSet[T: SupportsHashableAndRichComparison](BaseSortedSet[T]):
    """A `MutableSet` whose values are maintained in sorted order.

    A `SortedSet` uses a `set` for membership tests and set operations, and maintains an internal [`SortedList`][] of values.

    Values must be hashable and comparable.

    The hash and total ordering of values must not change while they are stored in the `SortedSet`.

    A `SortedSet` can be compared with a `set`, a `frozenset` or another `SortedSet`, using subset and superset relations:

    - They are equal if and only if each is a subset of the other.
    - The `SortedSet` is less than `other` if and only if it is a proper subset of it.
    - The `SortedSet` is greater than `other` if and only if it is a proper superset of it.

    Comparing with any other type returns `NotImplemented`.

    Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedSet`.

    Runtime complexity: `O(n*log(n))`

    Args:
        iterable (Iterable[T] | None): Initial values.

    Example:
        ```python
        from pyochain.collections.sorted import SortedSet

        ss = SortedSet([3, 1, 2, 5, 4])
        assert repr(ss) == "SortedSet([1, 2, 3, 4, 5])"
        assert SortedSet([1, 2]) < SortedSet([1, 2, 3])
        assert SortedSet([1, 2]) == {1, 2}
        assert SortedSet([1, 2]) >= frozenset({1})
        assert SortedSet([1, 2]) != [1, 2]
        ```
    """

    def __init__(self, iterable: Iterable[T] | None = None) -> None: ...
    @override
    def __xor__[O: SupportsHashableAndRichComparison](  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> SortedSet[T | O]: ...
    @override
    def __rxor__[O: SupportsHashableAndRichComparison](  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> SortedSet[T | O]: ...
    @override
    def __or__[O: SupportsHashableAndRichComparison](  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> SortedSet[T | O]: ...
    @override
    def __ror__[O: SupportsHashableAndRichComparison](  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> SortedSet[T | O]: ...
    @override
    def __rand__[O: SupportsHashableAndRichComparison](  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> SortedSet[O]: ...
    @override
    def __rsub__[O: SupportsHashableAndRichComparison](  # zuban: ignore[override]
        self, other: Iterable[O]
    ) -> SortedSet[O]: ...
    @override
    def union[O: SupportsHashableAndRichComparison](  # zuban: ignore[override]
        self, iterable: Iterable[O], /
    ) -> SortedSet[T | O]: ...
    @override
    def symmetric_difference[
        O: SupportsHashableAndRichComparison
    ](  # zuban: ignore[override]
        self, other: Iterable[O], /
    ) -> SortedSet[T | O]: ...
