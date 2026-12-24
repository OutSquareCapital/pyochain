# Adapted from python-sortedcontainers (https://github.com/grantjenks/python-sortedcontainers)
# Copyright 2014-2024 Grant Jenks — Licensed under the Apache License 2.0

from collections.abc import Iterable
from typing import Any, Generic, TypeVar, final, overload, override, type_check_only

from pyochain.abc import PyoItemsView, PyoKeysView, PyoSequence, PyoValuesView
from pyochain.builtins import Vec
from pyochain.collections.sorted import SortedSet

from ..._types import SupportsHashableAndRichComparison

_K_co = TypeVar("_K_co", covariant=True, bound=SupportsHashableAndRichComparison)
_V_co = TypeVar("_V_co", covariant=True)

@type_check_only
class BaseSortedView(Generic[_K_co, _V_co]):  # ruff: ignore[non-pep695-generic-class]
    def __delitem__[K: SupportsHashableAndRichComparison, V](
        self, index: int | slice
    ) -> None:
        """Remove the item at `index` from the underlying [`SortedDict`][].

        Supports `slice`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int | slice): `int` or `slice` for indexing.

        Raises:
            IndexError: If `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedDict
            import pytest

            sd = SortedDict(a=1, b=2, c=3)
            view = sd.keys()
            del view[0]
            assert sd == SortedDict(b=2, c=3)
            del view[-1]
            assert sd == SortedDict(b=2)
            del view[:]
            assert sd == SortedDict()
            with pytest.raises(IndexError):
                del view[10]
            ```
        """

@final
class SortedKeysView(
    BaseSortedView[_K_co, Any],
    PyoKeysView[_K_co],
    PyoSequence[_K_co],
    Generic[_K_co],  # ruff: ignore[non-pep695-generic-class]
):
    """A dynamic view of a [`SortedDict`][]'s keys.

    When the `SortedDict`'s keys change, the `SortedKeysView` reflects those changes.

    The `SortedKeysView` implements the `Set` and `Sequence` abstract base classes.

    Example:
        ```python
        from pyochain.collections.sorted import SortedDict

        data = Seq("a", "b", "c")

        skv = (
            data
            .iter()
            .enumerate()
            .map_star(lambda i, x: (x, i))
            .collect(SortedDict)
            .keys()
        )
        assert skv == Set(data)
        assert skv[0] == "a"
        assert skv[-1] == "c"
        assert skv[:] == Vec(data)
        assert repr(skv) == "SortedKeysView(SortedDict({'a': 0, 'b': 1, 'c': 2}))"
        ```
    """

    @overload
    def __getitem__(self, index: int) -> _K_co: ...
    @overload
    # pyrefly: ignore[invalid-variance]
    def __getitem__(self, index: slice) -> Vec[_K_co]: ...
    @override
    def __getitem__(self, index: int | slice) -> _K_co | Vec[_K_co]:
        """Return the key at `index` in the `SortedKeysView`.

        Supports `slice`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int | slice): `int` or `slice` for indexing.

        Returns:
            _K_co | Vec[_K_co]: The key, or a [`Vec`][] of keys for a `slice`.

        Raises:
            IndexError: If `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedDict
            import pytest

            skv = SortedDict(a=1, b=2, c=3).keys()
            assert skv[0] == "a"
            assert skv[-1] == "c"
            assert skv[:] == Vec("a", "b", "c")
            with pytest.raises(IndexError):
                skv[100]
            ```
        """

    @classmethod
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def _from_iterable(cls, it: Iterable[_K_co]) -> SortedSet[_K_co]:  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[invalid-generic-class, incompatible-method-override]  # zuban: ignore[override]
        ...

@final
class SortedItemsView(
    BaseSortedView[_K_co, _V_co],
    PyoItemsView[_K_co, _V_co],
    PyoSequence[tuple[_K_co, _V_co]],
    Generic[_K_co, _V_co],  # ruff:ignore[non-pep695-generic-class]
):  # ty: ignore[incompatible-method-override]
    """A dynamic view of a [`SortedDict`][]'s items.

    When the `SortedDict`'s items change, the `SortedItemsView` reflects those changes.

    The `SortedItemsView` implements the `Set` and `Sequence` abstract base classes.

    Example:
        ```python
        from pyochain.collections.sorted import SortedDict

        siv = SortedDict(a=1, b=2, c=3).items()
        assert siv[0] == ("a", 1)
        assert siv[-1] == ("c", 3)
        assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
        ```

    """

    @overload
    def __getitem__(self, index: int) -> tuple[_K_co, _V_co]: ...
    @overload
    # pyrefly: ignore[invalid-variance]
    def __getitem__(self, index: slice) -> Vec[tuple[_K_co, _V_co]]: ...
    @override
    def __getitem__(
        self, index: int | slice
    ) -> tuple[_K_co, _V_co] | Vec[tuple[_K_co, _V_co]]:
        """Return the item at `index` in the `SortedItemsView`.

        Supports `slice`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int | slice): `int` or `slice` for indexing.

        Returns:
            tuple[_K_co, _V_co] | Vec[tuple[_K_co, _V_co]]: The item, or a [`Vec`][] of items for a `slice`.

        Raises:
            IndexError: If `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedDict
            import pytest

            sd = SortedDict(a=1, b=2, c=3)
            siv = sd.items()
            assert siv[0] == ("a", 1)
            assert siv[-1] == ("c", 3)
            assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
            with pytest.raises(IndexError):
                siv[100]
            ```

        """

    @classmethod
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def _from_iterable(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
        cls,
        it: Iterable[tuple[_K_co, _V_co]],  # ty: ignore[invalid-generic-class]
    ) -> SortedSet[tuple[_K_co, _V_co]]: ...  # ty: ignore[invalid-type-arguments]

@final
class SortedValuesView(
    BaseSortedView[Any, _V_co],
    PyoValuesView[_V_co],
    PyoSequence[_V_co],
    Generic[_V_co],  # ruff: ignore[non-pep695-generic-class]
):
    """A dynamic view of a [`SortedDict`][]'s values, ordered by their keys.

    When the `SortedDict`'s values change, the `SortedValuesView` reflects those changes.

    The `SortedValuesView` implements the `Sequence` abstract base class.

    Example:
        ```python
        from pyochain.collections.sorted import SortedDict

        svv = SortedDict(a=2, b=1, c=3).values()
        assert svv[0] == 2
        assert svv[-1] == 3
        assert svv[:] == Vec(2, 1, 3)
        ```

    """

    @overload
    def __getitem__(self, index: int) -> _V_co: ...
    @overload
    # pyrefly: ignore[invalid-variance]
    def __getitem__(self, index: slice) -> Vec[_V_co]: ...
    @override
    def __getitem__(self, index: int | slice) -> _V_co | Vec[_V_co]:
        """Return the value at `index` in the `SortedValuesView`.

        Supports `slice`.

        Runtime complexity: `O(log(n))` -- approximate.

        Args:
            index (int | slice): `int` or `slice` for indexing.

        Returns:
            _V_co | Vec[_V_co]: The value, or a [`Vec`][] of values for a `slice`.

        Raises:
            IndexError: If `index` is out of range.

        Example:
            ```python
            from pyochain.collections.sorted import SortedDict
            import pytest

            sd = SortedDict(a=2, b=1, c=3)
            svv = sd.values()
            assert svv[0] == 2
            assert svv[-1] == 3
            assert svv[:] == Vec(2, 1, 3)
            with pytest.raises(IndexError):
                svv[100]
            ```
        """
