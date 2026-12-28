from __future__ import annotations

from collections import abc
from typing import TYPE_CHECKING, assert_type

from pyochain.builtins import Dict, Seq, Set, Vec

from ._utils import Animal, Dog

if TYPE_CHECKING:
    from pyochain import abc as pyoabc
    from pyochain.iterator import Peekable


type EntryData = list[tuple[object, tuple[str, ...]]]


def check_dict() -> None:
    _ = assert_type(Dict({"a": 1, "b": 2}), Dict[str, int])
    # Avoid automatic literal inference
    data = [("a", 1), ("b", 2)]
    _ = assert_type(Dict(data), Dict[str, int])
    _ = assert_type(Dict(a=1, b=2), Dict[str, int])
    _ = assert_type(Dict({"a": 1}, b=2), Dict[str, int])
    _ = assert_type(Dict.from_iter(data), Dict[str, int])


def check_immutables_covariance(seq: Seq[Dog], set_: Set[Dog]) -> None:
    _seq: Seq[Animal] = seq
    _set: Set[Animal] = set_


def check_iterables_covariance(failure: bool) -> None:
    base = Vec[Dog]
    _abc_iterable: pyoabc.PyoIterable[Animal] = base()
    _abc_iterator: pyoabc.PyoIterator[Animal] = base().iter()
    _abc_collection: pyoabc.PyoCollection[Animal] = base()
    _abc_sequence: pyoabc.PyoSequence[Animal] = base()
    _peekable_iterator: Peekable[Animal] = base().iter().peekable()
    _abc_set_immutable_pipe: pyoabc.PyoSet[Animal] = base().pipe(Set)
    _seq_immutable_pipe: Seq[Animal] = base().pipe(Seq)
    _abc_set_immutable: pyoabc.PyoSet[Animal] = Set(base())
    _seq_immutable: Seq[Animal] = Seq(base())
    if failure:
        # pyrefly: ignore [bad-assignment]
        _: pyoabc.PyoMutableSequence[Animal] = base()  # zuban: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        # pyrefly: ignore [bad-assignment, redefinition]
        _a: Vec[Animal] = base()  # zuban: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]


def covariance_pyomapping(data: EntryData) -> None:
    d = Dict[object, abc.Sequence[object]](data)
    _ = assert_type(d, Dict[object, abc.Sequence[object]])


def check_iterable_args(
    base: pyoabc.PyoIterable[Dog], canary: abc.Iterable[Dog]
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sized(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _container(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _collection(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_iterator_args(
    base: pyoabc.PyoIterator[Dog], canary: abc.Iterator[Dog]
) -> None:
    _iterable(base, canary)
    _iterator(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _sized(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _container(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _collection(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_sized_args(base: pyoabc.PyoSized, canary: abc.Sized) -> None:
    # pyrefly: ignore [bad-argument-type]
    _iterable(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _container(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _collection(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_reversible_args(
    base: pyoabc.PyoReversible[Dog], canary: abc.Reversible[Dog]
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sized(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _container(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _reversible(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _collection(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_container_args(
    base: pyoabc.PyoContainer[Animal], canary: abc.Container[Animal]
) -> None:
    # pyrefly: ignore [bad-argument-type]
    _iterable(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sized(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _container(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _collection(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_collection_args(
    base: pyoabc.PyoCollection[Dog], canary: abc.Collection[Dog]
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    _container(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _collection(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_sequence_args(
    base: pyoabc.PyoSequence[Dog], canary: abc.Sequence[Dog]
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    _container(base, canary)
    _reversible(base, canary)
    _collection(base, canary)
    _sequence(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_mutable_sequence_args(
    base: pyoabc.PyoMutableSequence[Dog], canary: abc.MutableSequence[Dog]
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    _container(base, canary)
    _reversible(base, canary)
    _collection(base, canary)
    _sequence(base, canary)
    _mutable_sequence(base, canary)


def check_mapping(
    base: pyoabc.PyoMapping[Animal, Animal], canary: abc.Mapping[Animal, Animal]
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    _container(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _collection(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _mapping(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _ = _mutable_mapping(base, canary)  # zuban: ignore[arg-type, func-returns-value]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mapping_view(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_mutable_mapping(
    base: pyoabc.PyoMutableMapping[Animal, Animal],
    canary: abc.MutableMapping[Animal, Animal],
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    _container(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _collection(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _mapping(base, canary)
    _ = _mutable_mapping(base, canary)  # zuban: ignore[func-returns-value]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mapping_view(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def check_mapping_view_args(
    base: pyoabc.PyoMappingView, canary: abc.MappingView
) -> None:
    # pyrefly: ignore [bad-argument-type]
    _iterable(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _container(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _collection(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _mapping_view(base, canary)


def check_items_view_args(
    base: pyoabc.PyoItemsView[Animal, Animal], canary: abc.ItemsView[Animal, Animal]
) -> None:
    # pyrefly: ignore [bad-argument-type]
    _iterable(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    _container(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _collection(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _mapping_view(base, canary)
    _items_view(base, canary)


def check_values_view_args(
    base: pyoabc.PyoValuesView[Animal], canary: abc.ValuesView[Animal]
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    _container(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _collection(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _mapping_view(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _keys_view(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _values_view(base, canary)


def check_keys_view_args(
    base: pyoabc.PyoKeysView[Animal], canary: abc.KeysView[Animal]
) -> None:
    _iterable(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _iterator(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _sized(base, canary)
    _container(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _reversible(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _collection(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    # pyrefly: ignore [bad-argument-type]
    _mutable_sequence(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    _mapping_view(base, canary)
    _keys_view(base, canary)
    # pyrefly: ignore [bad-argument-type]
    _values_view(base, canary)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def _iterable(*_: abc.Iterable[Animal]) -> None: ...
def _iterator(*_: abc.Iterator[Animal]) -> None: ...
def _sized(*_: abc.Sized) -> None: ...
def _container(*_: abc.Container[Animal]) -> None: ...
def _reversible(*_: abc.Reversible[Animal]) -> None: ...
def _collection(*_: abc.Collection[Animal]) -> None: ...
def _sequence(*_: abc.Sequence[Animal]) -> None: ...
def _mutable_sequence(*_: abc.MutableSequence[Dog]) -> None: ...
def _mapping_view(*_: abc.MappingView) -> None: ...
def _keys_view(*_: abc.KeysView[Animal]) -> None: ...
def _values_view(*_: abc.ValuesView[Animal]) -> None: ...
def _items_view(*_: abc.ItemsView[Animal, Animal]) -> None: ...
def _mapping(*_: abc.Mapping[Animal, Animal]) -> None: ...
def _mutable_mapping(*_: abc.MutableMapping[Animal, Animal]) -> None: ...
