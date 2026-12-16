# Adapted from python-sortedcontainers (https://github.com/grantjenks/python-sortedcontainers)
# Copyright 2014-2024 Grant Jenks — Licensed under the Apache License 2.0

from abc import ABC
from collections.abc import Callable, Hashable, Iterable, Mapping, MutableMapping
from typing import Self, final, overload, override, type_check_only

from _typeshed import SupportsGetItem, SupportsKeysAndGetItem

from pyochain._types import SupportsHashableAndRichComparison
from pyochain.abc import (
    PyoIterator,
    PyoMutableMapping,
    PyoReversible,
)
from pyochain.collections import (
    SortedItemsView,
    SortedKeysView,
    SortedValuesView,
)

from ._core import KeyedCollection, SortedCollection

type KeyFunc[K: Hashable, OT: SupportsHashableAndRichComparison] = Callable[[K], OT]

@type_check_only
class BaseSortedDict[K: SupportsHashableAndRichComparison, V](
    PyoMutableMapping[K, V], SortedCollection[K], PyoReversible[K], ABC
):
    def __or__[T1, T2](self, value: Mapping[K, T2], /) -> SortedDict[K, V | T2]: ...
    def __ror__[T1, T2](self, value: Mapping[K, T2], /) -> SortedDict[K, V | T2]: ...
    @override
    def __len__(self) -> int: ...
    @override
    def __getitem__(self, key: K) -> V: ...
    @override
    def __delitem__(self, key: K) -> None:
        """Remove the item identified by `key` from the `BaseSortedDict`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            key (K): Key of the item.

        Raises:
            KeyError: If `key` is not in the `BaseSortedDict`.

        Example:
            ```python
            import pytest
            from pyochain.collections import SortedDict

            sd = SortedDict(a=1, b=2, c=3)
            del sd["b"]
            assert sd == SortedDict(a=1, c=3)
            with pytest.raises(KeyError):
                del sd["z"]
            ```

        """

    @override
    def __iter__(self) -> PyoIterator[K]:
        """Return an `Iterator` over the keys of the `BaseSortedDict`.

        Adding or deleting items while iterating may skip or repeat keys.
        """

    @override
    def __reversed__(self) -> PyoIterator[K]:
        """Return a reverse `Iterator` over the keys of the `BaseSortedDict`.

        Adding or deleting items while iterating may skip or repeat keys.
        """

    @override
    def __setitem__(self, key: K, value: V) -> None:
        """Store `value` under `key` in the `BaseSortedDict`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            key (K): Key of the item.
            value (V): Value of the item.

        Example:
            ```python
            from pyochain.collections import SortedDict

            sd = SortedDict()
            sd["c"] = 3
            sd["a"] = 1
            sd["b"] = 2
            assert sd == SortedDict(a=1, b=2, c=3)
            ```

        """

    def __ior__(
        self, other: Iterable[tuple[K, V]] | SupportsKeysAndGetItem[K, V]
    ) -> Self: ...
    def __copy__(self) -> Self: ...
    def copy(self) -> Self:
        """Return a shallow copy of the `BaseSortedDict`.

        Runtime complexity: `O(n)`

        Returns:
            Self: A new `BaseSortedDict` with the same items.

        Example:
            ```python
            from pyochain.collections import SortedDict

            sd = SortedDict(b=2, a=1)
            copied = sd.copy()
            copied["c"] = 3
            assert sd == SortedDict(a=1, b=2)
            assert copied == SortedDict(a=1, b=2, c=3)
            ```
        """
    @override
    def clear(self) -> None:
        """Remove all items from the `BaseSortedDict`.

        Runtime complexity: `O(n)`

        Example:
            ```python
            from pyochain.collections import SortedDict

            sd = SortedDict(a=1, b=2)
            sd.clear()
            assert sd.len() == 0
            ```
        """

    @override
    def keys(self) -> SortedKeysView[K]:
        """Return a dynamic view of the `BaseSortedDict`'s keys.

        See [`SortedKeysView`][] for details.

        Returns:
            SortedKeysView[K]: A new `SortedKeysView`.

        Example:
            ```python
            from pyochain.collections import SortedDict

            assert SortedDict(b=2, a=1).keys()[0] == "a"
            ```
        """

    @override
    def items(self) -> SortedItemsView[K, V]:
        """Return a dynamic view of the `BaseSortedDict`'s items.

        See [`SortedItemsView`][] for details.

        Returns:
            SortedItemsView[K, V]: A new `SortedItemsView`.

        Example:
            ```python
            from pyochain.collections import SortedDict

            assert SortedDict(b=2, a=1).items()[0] == ("a", 1)
            ```
        """

    @override
    def values(self) -> SortedValuesView[V]:
        """Return a dynamic view of the `BaseSortedDict`'s values.

        The values are ordered by their keys.

        See [`SortedValuesView`][] for details.

        Returns:
            SortedValuesView[V]: A new `SortedValuesView`.

        Example:
            ```python
            from pyochain.collections import SortedDict

            assert SortedDict(b=1, a=2).values()[0] == 2
            ```
        """

    @overload
    def pop(self, key: K, /) -> V: ...
    @overload
    def pop(self, key: K, default: V, /) -> V: ...
    @overload
    def pop[T](self, key: K, default: T, /) -> V | T: ...
    @override
    def pop[T](self, key: K, default: T = ..., /) -> V | T:
        """Remove the item identified by `key` and return its value.

        If `key` is not found, return `default` if given.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            key (K): Key of the item.
            default (T): Value to return if `key` is not found.

        Returns:
            V | T: Value of the item, or `default`.

        Raises:
            KeyError: If `key` is not found and `default` is not given.

        Example:
            ```python
            from pyochain.collections import SortedDict
            import pytest

            sd = SortedDict(a=1, b=2, c=3)
            assert sd.pop("c") == 3
            assert sd.pop("z", 26) == 26
            with pytest.raises(KeyError):
                sd.pop("y")
            ```
        """

    @override
    def popitem(self, index: int = -1) -> tuple[K, V]:
        """Remove and return the `(key, value)` pair at `index` in the `BaseSortedDict`.

        `index` defaults to -1, the last item in the `BaseSortedDict`. Specify `index=0` for the first item.

        Runtime complexity: `O(log(n))`

        Args:
            index (int): Index of the item.

        Returns:
            tuple[K, V]: Key and value pair.

        Raises:
            KeyError: If the `BaseSortedDict` is empty.
            IndexError: If `index` is out of range.

        Example:
            ```python
            from pyochain.collections import SortedDict
            import pytest

            sd = SortedDict(a=1, b=2, c=3)
            assert sd.popitem() == ("c", 3)
            assert sd.popitem(0) == ("a", 1)
            with pytest.raises(IndexError):
                sd.popitem(100)
            ```

        """

    def peekitem(self, index: int = -1) -> tuple[K, V]:
        """Return the `(key, value)` pair at `index` in the `BaseSortedDict`.

        `index` defaults to -1, the last item in the `BaseSortedDict`.

        Specify `index=0` for the first item.

        Unlike [`popitem`][], the `BaseSortedDict` is not modified.

        Runtime complexity: `O(log(n))`

        Args:
            index (int): Index of the item.

        Returns:
            tuple[K, V]: Key and value pair.

        Raises:
            IndexError: If the `BaseSortedDict` is empty or `index` is out of range.

        Example:
            ```python
            from pyochain.collections import SortedDict
            import pytest

            sd = SortedDict(a=1, b=2, c=3)
            assert sd.peekitem() == ("c", 3)
            assert sd.peekitem(0) == ("a", 1)
            with pytest.raises(IndexError):
                sd.peekitem(100)
            ```
        """

    @overload
    def setdefault[T](
        self: MutableMapping[K, T | None], key: K, default: None = None, /
    ) -> T | None: ...
    @overload
    def setdefault(self, key: K, default: V, /) -> V: ...
    @override
    def setdefault[T](self, key: K, default: V | T | None = None, /) -> V | T | None:
        """Return the value of the item identified by `key`, inserting `default` if `key` is missing.

        If `key` is in the `BaseSortedDict`, return its value.

        Otherwise, insert `key` with value `default` and return `default`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            key (K): Key of the item.
            default (V | T | None): Value to insert if `key` is missing.

        Returns:
            V | T | None: Value of the item identified by `key`.

        Example:
            ```python
            from pyochain.collections import SortedDict

            sd = SortedDict()
            assert sd.setdefault("a", 1) == 1
            assert sd.setdefault("a", 10) == 1
            assert sd == SortedDict(a=1)
            ```
        """

    @overload
    def update(self, m: SupportsKeysAndGetItem[K, V], /) -> None: ...
    @overload
    def update(
        self: SupportsGetItem[str, V], m: SupportsKeysAndGetItem[str, V], /, **kwargs: V
    ) -> None: ...
    @overload
    def update(self, m: Iterable[tuple[K, V]], /) -> None: ...
    @overload
    def update(
        self: SupportsGetItem[str, V], m: Iterable[tuple[str, V]], /, **kwargs: V
    ) -> None: ...
    @overload
    def update(self: SupportsGetItem[str, V], /, **kwargs: V) -> None: ...
    @override
    def update(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        m: SupportsKeysAndGetItem[K, V] | Iterable[tuple[K, V]] = (),
        /,
        **kwargs: V,
    ) -> None:
        """Update the `BaseSortedDict` in place with items from `m` and `kwargs`.

        Overwrites existing items.

        `m` may be:

        - a `Mapping`
        - an `Iterable` of `(key, value)` pairs

        Keyword arguments are added as items with `str` keys.

        See [`SortedDict`][] for details.

        Args:
            m (SupportsKeysAndGetItem[K, V] | Iterable[tuple[K, V]]): `Mapping` or `Iterable` of `(key, value)` pairs.
            **kwargs (V): Items with `str` keys.

        Example:
            ```python
            from pyochain.collections import SortedDict

            sd = SortedDict(a=1)
            sd.update({"c": 3}, b=2)
            sd.update([("a", 0)])
            assert sd == SortedDict(a=0, b=2, c=3)
            ```
        """

@final
class SortedDict[K: SupportsHashableAndRichComparison, V](BaseSortedDict[K, V]):
    """A `MutableMapping` whose keys are maintained in sorted order.

    A `SortedDict` uses an internal `dict` to store items and maintains a [`SortedList`][] of keys.

    Keys must be hashable and comparable.

    The hash and total ordering of keys must not change while they are stored in the `SortedDict`.

    A `SortedDict` may only be compared for equality and inequality, with any other `Mapping`.

    Optional `iterable` argument provides an initial `Mapping`, or `Iterable` of `(key, value)` pairs, to initialize the `SortedDict`.

    If a key is seen more than once, the last value associated with it is stored.

    Keyword arguments are added as items with `str` keys.

    If a key is given both in `iterable` and as a keyword argument, the keyword argument's value is stored.

    Example:
        ```python
        from pyochain.collections import SortedDict
        import pytest

    If a key is specified both in the positional argument and as a keyword argument,
    the value associated with the keyword is stored in the `SortedDict`.

    Sorted dict keys must be hashable, per the requirement for Python's `dict`.

    Keys must also be comparable, per the requirement for sorted lists.

    ```python
    from pyochain.collections import SortedDict

    d = {"a": 1, "b": 2}

    assert SortedDict([("a", 1), ("b", 2)]) == d
    assert SortedDict({"a": 1, "b": 2}) == d
    assert SortedDict(a=1, b=2) == d
    ```

        assert SortedDict([("a", 1), ("b", 2)]) == d
        assert SortedDict({"a": 1, "b": 2}) == d
        assert SortedDict(a=1, b=2) == d
        assert SortedDict([("a", 0), ("a", 1)], b=2) == d
        assert SortedDict(a=1) != d
        with pytest.raises(TypeError):
            SortedDict(a=1) < SortedDict(a=1, b=2)
        ```
    """

    def __new__(
        cls, iterable: Iterable[tuple[K, V]] | Mapping[K, V] = (), **kwargs: V
    ) -> Self: ...
    @override
    def copy(self) -> Self: ...

@final
class SortedKeyDict[
    K: SupportsHashableAndRichComparison,
    V,
    OT: SupportsHashableAndRichComparison,
](BaseSortedDict[K, V], KeyedCollection[K, OT]):
    """A `MutableMapping` whose keys are maintained in sorted order based on a key function.

    The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each dictionary key.

    It must be passed positionally, before all other arguments.

    Keys must be hashable, and the results of the key function must be comparable.

    Optional `iterable` argument provides an initial `Mapping`, or `Iterable` of `(key, value)` pairs, to initialize the `SortedKeyDict`.

    If a key is seen more than once, the last value associated with it is stored.

    Keyword arguments are added as items with `str` keys. If a key is given both in `iterable` and as a keyword argument, the keyword argument's value is stored.

    Example:
        ```python
        from pyochain.collections import SortedKeyDict
        from operator import neg

        skd = SortedKeyDict(neg, [(1, "a"), (2, "b")])
        assert skd == {1: "a", 2: "b"}
        assert repr(skd) == "SortedKeyDict(<built-in function neg>, {2: 'b', 1: 'a'})"
        assert skd.peekitem(0) == (2, "b")
        ```
    """

    def __new__(
        cls,
        key: KeyFunc[K, OT],
        iterable: Iterable[tuple[K, V]] | Mapping[K, V] = (),
        /,
        **kwargs: V,
    ) -> Self: ...
    @override
    # pyrefly: ignore [bad-override]
    def __ror__[T1, T2](  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[invalid-method-override]
        self, value: Mapping[K, T2], /
    ) -> SortedKeyDict[K, V | T2, OT]: ...
    @override
    # pyrefly: ignore [bad-override]
    def __or__[T1, T2](  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[invalid-method-override]
        self, value: Mapping[K, T2], /
    ) -> SortedKeyDict[K, V | T2, OT]: ...
