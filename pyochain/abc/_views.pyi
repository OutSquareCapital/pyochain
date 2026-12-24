"""ABC views types.

## Implementation Notes

We are forced to use legacy `TypeVar` syntax here due to concrete limitations of the typing system.

`typeshed` explicitely ignore some typing warnings.

<https://github.com/python/typing/pull/273>

## Update

Now that basedpyright is in maintainance mode, and after some (painful) investigations when trying to make `pyochain` compatible with `ty`/pyrefly,

it appears that `typeshed` is actually at fault here for the variance issues, and pyright can be silenced by the `TypeVar` legacy syntax.

`ty` and `pyrefly` both correctly infer the variance of the class, without needing legacy syntax.

It remains to be decided if we want to keep supporting `pyright` or not.
"""

from collections.abc import (
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    MappingView,
    Sized,
    ValuesView,
)
from typing import Any, Generic, Self, TypeVar, override

from _typeshed import SupportsGetItemViewable, Viewable

from pyochain.abc import PyoCollection, PyoSet, PyoSized
from pyochain.builtins import SetMut

_K_co = TypeVar("_K_co", covariant=True)
_V_co = TypeVar("_V_co", covariant=True)

class PyoMappingView(MappingView, PyoSized):
    """Extends both `MappingView` from `collections.abc` and [`PyoCollection[T]`][PyoCollection].

    Is the base class shared by the views returned by [`PyoMapping`][] methods.
    """
    def __init__(self, mapping: Sized) -> None: ...
    @override
    def __len__(self) -> int: ...

# pyrefly: ignore[unsafe-multiple-inheritance]
class PyoKeysView(PyoMappingView, PyoSet[_K_co], KeysView[_K_co]):  # pyright: ignore[reportUnsafeMultipleInheritance]
    """A view of the keys in a pyochain mapping.

    Keys views support set-like operations since dictionary keys are unique.

    See Also:
        [`PyoMapping::keys`][abc._mappings.PyoMapping.keys]: Method that returns this view.
    """

    def __init__(self, mapping: Viewable[_K_co]) -> None: ...
    @override
    def __contains__(self, key: object, /) -> bool: ...
    @override
    def __iter__(self) -> Iterator[_K_co]: ...
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __and__(self, other: Iterable[Any], /) -> SetMut[_K_co]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[invalid-generic-class, incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore [bad-override]
    def __rand__[T](self, other: Iterable[T], /) -> SetMut[T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __or__[T](self, other: Iterable[T], /) -> SetMut[_K_co | T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __ror__[T](self, other: Iterable[T], /) -> SetMut[_K_co | T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __sub__[T](self, other: Iterable[Any], /) -> SetMut[_K_co]: ...  # pyright: ignore[reportIncompatibleMethodOverride ] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore [bad-override]
    def __rsub__[T](self, other: Iterable[T], /) -> SetMut[T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __xor__[T](self, other: Iterable[T], /) -> SetMut[_K_co | T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __rxor__[T](self, other: Iterable[T], /) -> SetMut[_K_co | T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @classmethod
    @override
    # pyrefly: ignore [bad-override]
    def _from_iterable[S](cls, it: Iterable[S], /) -> SetMut[S]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[invalid-variance]
    def intersection(self, other: Iterable[Any], /) -> SetMut[_K_co]: ...  # ty: ignore[invalid-generic-class]
    @override
    def union[S, T](self: PyoKeysView[S], other: Iterable[T], /) -> SetMut[S | T]: ...
    @override
    # pyrefly: ignore[invalid-variance]
    def difference(self, other: Iterable[Any], /) -> SetMut[_K_co]: ...  # ty: ignore[invalid-generic-class]
    @override
    def symmetric_difference[S, T](
        self: PyoKeysView[S], other: Iterable[T], /
    ) -> SetMut[S | T]: ...

# pyrefly: ignore[unsafe-multiple-inheritance]
class PyoValuesView[V](PyoMappingView, PyoCollection[V], ValuesView[V]):  # pyright: ignore[reportUnsafeMultipleInheritance]
    """A view of the values in a pyochain mapping.

    See Also:
        [`PyoMapping::values`][abc._mappings.PyoMapping.values]: Method that returns this view.
    """
    def __new__(cls, mapping: SupportsGetItemViewable[Any, V]) -> Self: ...  # pyright: ignore[reportInconsistentConstructor]
    @override
    def __contains__(self, value: object, /) -> bool: ...
    @override
    def __iter__(self) -> Iterator[V]: ...

# pyrefly: ignore[unsafe-multiple-inheritance]
class PyoItemsView(  # pyright: ignore[reportUnsafeMultipleInheritance]
    PyoMappingView,
    PyoSet[tuple[_K_co, _V_co]],
    ItemsView[_K_co, _V_co],
    Generic[_K_co, _V_co],  # ruff:ignore[non-pep695-generic-class]
):
    """A view of the items (key-value pairs) in a pyochain mapping.

    Items are represented as tuples of `(key, value)` pairs, and the view supports set-like operations.

    See Also:
        [`PyoMapping::items`][PyoMapping.items]: Method that returns this view.
    """
    def __new__(cls, mapping: SupportsGetItemViewable[_K_co, _V_co]) -> Self: ...  # pyright: ignore[reportInconsistentConstructor]
    @override
    # pyrefly: ignore [bad-override]
    def __contains__(self, item: tuple[object, object], /) -> bool: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    def __iter__(self) -> Iterator[tuple[_K_co, _V_co]]: ...
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __and__(self, other: Iterable[Any], /) -> SetMut[tuple[_K_co, _V_co]]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[invalid-generic-class, incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore [bad-override]
    def __rand__[T](self, other: Iterable[T], /) -> SetMut[T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __or__[T](self, other: Iterable[T], /) -> SetMut[tuple[_K_co, _V_co] | T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __ror__[T](self, other: Iterable[T], /) -> SetMut[tuple[_K_co, _V_co] | T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __sub__[T](self, other: Iterable[Any], /) -> SetMut[tuple[_K_co, _V_co]]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore [bad-override]
    def __rsub__[T](self, other: Iterable[T], /) -> SetMut[T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __xor__[T](self, other: Iterable[T], /) -> SetMut[tuple[_K_co, _V_co] | T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @override
    # pyrefly: ignore[bad-override, invalid-variance]
    def __rxor__[T](self, other: Iterable[T], /) -> SetMut[tuple[_K_co, _V_co] | T]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]  # zuban: ignore[override]
    @classmethod
    @override
    def _from_iterable[S](cls, it: Iterable[S], /) -> set[S]: ...
    @override
    # pyrefly: ignore[invalid-variance]
    def intersection(self, other: Iterable[Any], /) -> SetMut[tuple[_K_co, _V_co]]: ...  # ty: ignore[invalid-generic-class]
    @override
    # pyrefly: ignore[invalid-variance]
    def union[T](self, other: Iterable[T], /) -> SetMut[tuple[_K_co, _V_co] | T]: ...
    @override
    # pyrefly: ignore[invalid-variance]
    def difference(self, other: Iterable[Any], /) -> SetMut[tuple[_K_co, _V_co]]: ...  # ty: ignore[invalid-generic-class]
    @override
    # pyrefly: ignore[invalid-variance]
    def symmetric_difference[T](
        self, other: Iterable[T], /
    ) -> SetMut[tuple[_K_co, _V_co] | T]: ...
